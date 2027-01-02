// =============================================================================
// Wave-140-A CPU test: DSA MQA M=12 full-occupancy planner + 0-ULP split-reduce oracle
// + HIP-graph-replay arrival protocol. 0 % GPU, pure C++20, clang-strict clean.
//
//   g++   -std=c++20 -O1 -g -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined -I<include> this.cpp
//   clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -Wpedantic -I<include> this.cpp
//   (-DW140A_SETTINGS_REGISTRY_PATH=... -DW140A_KERNELS_CU_PATH=... -DW140A_GRAPH_ANY_ORDER_PATH=...
//    enable the source-consistency guards; without them those guards print NOT RUN.)
// =============================================================================
#include "nemochonk_w140_a_dsa_mqa_fused_reduce.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace w = hf::nemochonk::w140a;
namespace o = hf::nemochonk::w140a::oracle;

static int g_mismatches = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); ++g_mismatches; } } while (0)

// ---------------------------------------------------------------------------
// 1) Planner: compile-time facts (constexpr) + the live B=4,K=2 -> M=12 regime
// ---------------------------------------------------------------------------
static void test_planner_constexpr() {
    using w::kAuditedDsaFastScratch;
    using enum w::PlanReason;
    // Legacy launcher formula, replicated exactly.
    static_assert(w::legacy_max_s_for_m(12) == 5);
    static_assert(w::legacy_max_s_for_m(1) == 64);
    static_assert(w::legacy_max_s_for_m(64) == 1);
    static_assert(w::legacy_max_s_for_m(65) == 1);
    static_assert(w::legacy_want_s(12, 16, 5) == 5);
    static_assert(w::legacy_want_s(12, 16, 64) == 5);    // clamped
    static_assert(w::legacy_want_s(12, 16, 0) == 1);     // clamped up
    static_assert(w::legacy_want_s(12, 33, 5) == 1);     // n_heads > 32 -> 1
    static_assert(w::legacy_want_s(65, 16, 5) == 1);     // M > 64 -> 1
    // True scratch capacity: M * n_heads * num_splits <= 2048 (NOT M * num_splits <= 64).
    static_assert(w::scratch_max_splits(12, 16, kAuditedDsaFastScratch) == 10);  // 2048 / 192
    static_assert(w::scratch_max_splits(12, 32, kAuditedDsaFastScratch) == 5);   // 2048 / 384  (== legacy proxy)
    static_assert(w::scratch_max_splits(1, 16, kAuditedDsaFastScratch) == 64);   // capped at DSA_FAST_MAX_SPLITS
    static_assert(w::scratch_max_splits(64, 32, kAuditedDsaFastScratch) == 1);
    static_assert(w::scratch_max_splits(0, 16, kAuditedDsaFastScratch) == 0);
    static_assert(kAuditedDsaFastScratch.split_ml_bytes == 8192);
    static_assert(kAuditedDsaFastScratch.split_o_bytes == 2097152);
    static_assert(w::kArrivalSlots == 128);
    // Live regime: fused, want_s 5 -> 8, 96 CTAs == 100 % of 96 CUs, 1536 slots <= 2048.
    constexpr w::FusedReducePlan live = w::solve_plan(12, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 5, 8, false, false);
    static_assert(live.use_fused && live.reason == kFused);
    static_assert(live.q_groups == 1);
    static_assert(live.legacy_want_s == 5 && live.fused_want_s == 8 && live.scratch_max_s == 10);
    static_assert(live.main_ctas == 96 && live.occupancy_pct == 100);
    static_assert(live.legacy_reduce_ctas == 192);
    static_assert(live.split_slots_needed == 1536);
    static_assert(live.split_slots_needed * 4 <= kAuditedDsaFastScratch.split_ml_bytes);
    static_assert(live.split_slots_needed * 256 * 4 <= kAuditedDsaFastScratch.split_o_bytes);
    // Strict-parity request (target == legacy want_s) keeps the legacy split count.
    static_assert(w::solve_plan(12, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 5, 5, false, false).fused_want_s == 5);
    // Fail-closed matrix.
    static_assert(w::solve_plan(12, 16, 256, 2048, kAuditedDsaFastScratch, false, false, 5, 8, false, false).reason == kDisabled);
    static_assert(w::solve_plan(0, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 5, 8, false, false).reason == kBadM);
    static_assert(w::solve_plan(65, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 5, 8, false, false).reason == kBadM);
    static_assert(w::solve_plan(12, 0, 256, 2048, kAuditedDsaFastScratch, false, true, 5, 8, false, false).reason == kBadHeads);
    static_assert(w::solve_plan(12, 33, 256, 2048, kAuditedDsaFastScratch, false, true, 5, 8, false, false).reason == kBadHeads);
    static_assert(w::solve_plan(12, 16, 128, 2048, kAuditedDsaFastScratch, false, true, 5, 8, false, false).reason == kBadD);
    static_assert(w::solve_plan(12, 16, 256, 63, kAuditedDsaFastScratch, false, true, 5, 8, false, false).reason == kTopkTooSmall);
    static_assert(w::solve_plan(12, 16, 256, 2048, kAuditedDsaFastScratch, true, true, 5, 8, false, false).reason == kLseRequested);
    static_assert(w::solve_plan(12, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 5, 8, true, false).reason == kLogmBias);
    // Wave-141-A: d_early_stop is NOT a blocker any more (block-uniform latch + always-arrive counter).
    static_assert(w::solve_plan(12, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 5, 8, false, true).reason == kFused);
    static_assert(w::solve_plan(12, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 5, 8, false, true).early_stop);
    static_assert(!w::solve_plan(12, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 5, 8, false, false).early_stop);
    // A scratch that cannot even hold the legacy split count -> refuse.
    constexpr w::ScratchCapacity tiny{static_cast<size_t>(12) * 16 * 4 * 3, static_cast<size_t>(12) * 16 * 256 * 4 * 3};  // 3 splits only
    static_assert(w::scratch_max_splits(12, 16, tiny) == 3);
    static_assert(w::solve_plan(12, 16, 256, 2048, tiny, false, true, 5, 8, false, false).reason == kScratchTooSmall);
    // Scratch fits 8 but not the target -> fused at the max safe want_s (fail-closed on the bound, not on the flag).
    constexpr w::ScratchCapacity six{static_cast<size_t>(12) * 16 * 4 * 6, static_cast<size_t>(12) * 16 * 256 * 4 * 6};  // 6 splits
    static_assert(w::scratch_max_splits(12, 16, six) == 6);
    constexpr w::FusedReducePlan six_p = w::solve_plan(12, 16, 256, 2048, six, false, true, 5, 8, false, false);
    static_assert(six_p.use_fused && six_p.fused_want_s == 6 && six_p.main_ctas == 72);
    // Wave-141-A: the Wave-140 kRegression fallback is gone. M=1 wanted 64 legacy splits, target 8 is
    // fewer -> the planner now RAISES the fused split count to the legacy one instead of falling back.
    constexpr w::FusedReducePlan m1 = w::solve_plan(1, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 64, 8, false, false);
    static_assert(m1.use_fused && m1.reason == kFused && m1.fused_want_s == 64 && m1.legacy_want_s == 64);
    static_assert(m1.main_ctas == 64 && m1.split_slots_needed == 1024);
    // The live B=4 verify regimes: M = 1..7 with the long-context legacy count 64 / M (all > 8 in W140).
    constexpr w::FusedReducePlan m2 = w::solve_plan(2, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 32, 8, false, false);
    static_assert(m2.use_fused && m2.fused_want_s == 32 && m2.main_ctas == 64);
    constexpr w::FusedReducePlan m4 = w::solve_plan(4, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 16, 8, false, true);
    static_assert(m4.use_fused && m4.fused_want_s == 16 && m4.legacy_want_s == 16 && m4.main_ctas == 64);
    static_assert(m4.split_slots_needed == 1024 && m4.split_slots_needed * 256 * 4 <= kAuditedDsaFastScratch.split_o_bytes);
    constexpr w::FusedReducePlan m5 = w::solve_plan(5, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 12, 8, false, false);
    static_assert(m5.use_fused && m5.fused_want_s == 12 && m5.main_ctas == 60);
    constexpr w::FusedReducePlan m6 = w::solve_plan(6, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 10, 8, false, false);
    static_assert(m6.use_fused && m6.fused_want_s == 10 && m6.main_ctas == 60);
    constexpr w::FusedReducePlan m7 = w::solve_plan(7, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 9, 8, false, false);
    static_assert(m7.use_fused && m7.fused_want_s == 9 && m7.main_ctas == 63);
    constexpr w::FusedReducePlan m8 = w::solve_plan(8, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 8, 8, false, false);
    static_assert(m8.use_fused && m8.fused_want_s == 8 && m8.main_ctas == 64);
    constexpr w::FusedReducePlan m16 = w::solve_plan(16, 16, 256, 2048, kAuditedDsaFastScratch, false, true, 4, 8, false, false);
    static_assert(m16.use_fused && m16.fused_want_s == 8 && m16.main_ctas == 128);
    static_assert(m16.split_slots_needed == 2048);   // exactly the audited scratch
    // n_heads > 16 (q_groups != 1) stays on the legacy h32 WMMA path - now named by the planner.
    constexpr w::FusedReducePlan h32 = w::solve_plan(12, 32, 256, 2048, kAuditedDsaFastScratch, false, true, 5, 8, false, false);
    static_assert(!h32.use_fused && h32.reason == kQGroupsNotFusable && h32.q_groups == 2);
    static_assert(w::kPlanReasonCount == 12);
    std::puts("PASS planner constexpr (static_asserts) + live regime M=12/H=16: legacy want_s=5 -> fused want_s=8, 96 CTAs, 1536/2048 slots");
}

static void test_planner_runtime_sweep() {
    // Monotonic safety over the whole eligible domain: fused never uses fewer splits than legacy,
    // never exceeds the true scratch bound, and needs <= 2048 slots.
    for (int M = 1; M <= 64; ++M) {
        for (int nh : {1, 2, 8, 15, 16, 17, 20, 31, 32}) {
            for (int req = 1; req <= 64; ++req) {
                const w::FusedReducePlan p = w::solve_plan(M, nh, 256, 2048, w::kAuditedDsaFastScratch, false, true, req, 8, false, false);
                if (!p.use_fused) { CHECK(p.fused_want_s == 0 || p.fused_want_s < p.legacy_want_s || p.fused_want_s <= 1, "M=%d nh=%d: not fused but fused_want_s=%d", M, nh, p.fused_want_s); continue; }
                CHECK(p.fused_want_s >= p.legacy_want_s, "M=%d nh=%d req=%d: fused %d < legacy %d", M, nh, req, p.fused_want_s, p.legacy_want_s);
                CHECK(p.fused_want_s <= p.scratch_max_s, "M=%d nh=%d: %d > scratch %d", M, nh, p.fused_want_s, p.scratch_max_s);
                // Wave-141-A: the fused count may exceed the occupancy target, it may never exceed the
                // legacy count or the split-kernel LDS/scratch bounds.
                CHECK(p.fused_want_s <= std::max(8, p.legacy_want_s), "M=%d nh=%d: %d > max(target, legacy)", M, nh, p.fused_want_s);
                CHECK(p.fused_want_s <= w::kMaxSplits, "M=%d nh=%d: %d > DSA_FAST_MAX_SPLITS", M, nh, p.fused_want_s);
                CHECK(p.split_slots_needed <= static_cast<size_t>(w::kScratchSlots), "M=%d nh=%d: slots %zu", M, nh, p.split_slots_needed);
                CHECK(static_cast<size_t>(M) * static_cast<size_t>(nh) * static_cast<size_t>(p.fused_want_s) == p.split_slots_needed, "slot arithmetic");
                CHECK(p.q_groups * w::kHeadsPerGroup >= nh && (p.q_groups - 1) * w::kHeadsPerGroup < nh, "q_groups %d for nh %d", p.q_groups, nh);
                CHECK(p.main_ctas == M * p.q_groups * p.fused_want_s, "main_ctas");
                CHECK(p.legacy_reduce_ctas == M * nh, "reduce ctas");
                // The M=12 live regime must be the one reaching 100 %.
                if (M == 12 && nh == 16) { CHECK(p.fused_want_s == 8 && p.occupancy_pct == 100, "live regime"); }
            }
        }
    }
    std::puts("PASS planner runtime sweep M=1..64 x n_heads x mqa_splits=1..64: fused >= legacy, <= scratch bound, <= 2048 slots");
}

// Wave-141-A: the live domain must have ZERO fallbacks. The launcher derives mqa_splits from
// compute_dsa_mqa_splits_bucketed(est_sel, M, 256, n_heads) (kernels.cuh:300):
//   est_sel < 1024 -> clamp(max(16 / M, 4), 1, 64 / M)
//   else           -> 64 / M
// which is exactly the legacy want_s the launcher would use. Every such call must fuse now.
static int live_mqa_splits(int est_sel, int M) {
    if (M <= 0 || M > 16 || est_sel < 256) return 1;
    const int max_s_for_m = (64 / M > 1) ? (64 / M) : 1;
    if (est_sel < 1024) {
        const int mid = (16 / M > 4) ? (16 / M) : 4;
        return (mid < max_s_for_m) ? mid : max_s_for_m;
    }
    return max_s_for_m;
}

static void test_planner_live_domain_no_fallback() {
    using enum w::PlanReason;
    size_t calls = 0, fused = 0;
    for (int M = 1; M <= 16; ++M) {
        for (int est : {256, 512, 1023, 1024, 2048, 16384, 131072}) {
            for (bool early_stop : {false, true}) {
                const int req = live_mqa_splits(est, M);
                if (req <= 1) continue;   // the launcher never enters the fused block (want_s > 1 gate)
                const int top_k = std::max(est, 256);
                const w::FusedReducePlan p = w::solve_plan(M, 16, 256, top_k, w::kAuditedDsaFastScratch,
                                                           /*out_lse=*/false, /*enabled=*/true, req, 8,
                                                           /*logm=*/false, early_stop);
                ++calls;
                if (p.use_fused) ++fused;
                CHECK(p.use_fused, "LIVE FALLBACK M=%d est_sel=%d req=%d -> %s", M, est, req, w::plan_reason_name(p.reason));
                CHECK(p.fused_want_s >= p.legacy_want_s, "M=%d est=%d: fused %d < legacy %d", M, est, p.fused_want_s, p.legacy_want_s);
                CHECK(p.split_slots_needed <= static_cast<size_t>(w::kScratchSlots), "M=%d est=%d: slots", M, est);
                CHECK(p.early_stop == early_stop, "early_stop flag must be mirrored");
            }
        }
    }
    // And the negative domain still fails closed, per reason.
    CHECK(w::solve_plan(4, 32, 256, 2048, w::kAuditedDsaFastScratch, false, true, 16, 8, false, false).reason == kQGroupsNotFusable, "h32");
    CHECK(w::solve_plan(4, 16, 128, 2048, w::kAuditedDsaFastScratch, false, true, 16, 8, false, false).reason == kBadD, "D");
    CHECK(w::solve_plan(4, 16, 256, 2048, w::kAuditedDsaFastScratch, true, true, 16, 8, false, false).reason == kLseRequested, "lse");
    CHECK(w::solve_plan(4, 16, 256, 2048, w::kAuditedDsaFastScratch, false, true, 16, 8, true, false).reason == kLogmBias, "logm");
    CHECK(w::solve_plan(4, 16, 256, 63, w::kAuditedDsaFastScratch, false, true, 16, 8, false, false).reason == kTopkTooSmall, "topk");
    std::printf("PASS live domain no-fallback sweep: %zu/%zu fused (M=1..16 x est_sel buckets x early_stop on/off), negative domain still fail-closed\n", fused, calls);
}

// ---------------------------------------------------------------------------
// 2) 0-ULP oracle: legacy dsa_mqa_split_reduce_d256  vs  fused last-CTA epilogue
// ---------------------------------------------------------------------------
namespace {

struct SplitData {
    std::vector<float> m, l, o;  // [M*H*S], [M*H*S], [M*H*S*256]
};

enum class DataKind : uint8_t { kNormal, kSomeEmpty, kAllEmpty, kExtreme, kDegenerate };

template <typename Rng>
static SplitData make_splits(int M, int H, int S, DataKind kind, Rng& rng) {
    const size_t rows = static_cast<size_t>(M) * static_cast<size_t>(H);
    SplitData d;
    d.m.resize(rows * static_cast<size_t>(S));
    d.l.resize(rows * static_cast<size_t>(S));
    d.o.resize(rows * static_cast<size_t>(S) * static_cast<size_t>(w::kSplitD));
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_real_distribution<float> logit(-30.f, 30.f);
    std::uniform_real_distribution<float> acc(-2.f, 2.f);
    std::uniform_real_distribution<float> big(-3.0e38f, 3.0e38f);
    for (size_t r = 0; r < rows; ++r) {
        for (int s = 0; s < S; ++s) {
            const size_t sl = r * static_cast<size_t>(S) + static_cast<size_t>(s);
            bool valid = true;
            switch (kind) {
                case DataKind::kNormal:     d.m[sl] = logit(rng); d.l[sl] = u01(rng) * 1000.f + 1.0f; break;
                case DataKind::kSomeEmpty:  valid = (u01(rng) > 0.35f); d.m[sl] = valid ? logit(rng) : -std::numeric_limits<float>::max(); d.l[sl] = valid ? (u01(rng) * 1000.f) : 0.0f; break;
                case DataKind::kAllEmpty:   d.m[sl] = -std::numeric_limits<float>::max(); d.l[sl] = 0.0f; break;
                case DataKind::kExtreme:    d.m[sl] = (u01(rng) < 0.5f) ? 80.f : -80.f; d.l[sl] = (u01(rng) < 0.5f) ? 1.0e30f : 1.0e-20f; break;
                case DataKind::kDegenerate: d.m[sl] = (u01(rng) < 0.5f) ? -std::numeric_limits<float>::max() : logit(rng); d.l[sl] = u01(rng) * 1.0e-3f; break;
            }
            (void)valid;
            for (int k = 0; k < w::kSplitD; ++k) {
                d.o[sl * static_cast<size_t>(w::kSplitD) + static_cast<size_t>(k)] = (kind == DataKind::kExtreme) ? big(rng) : acc(rng);
            }
        }
    }
    return d;
}

// Random arrival order per (m, qg) block: a fresh permutation of 0..S-1.
template <typename Rng>
static std::vector<int> make_perms(int M, int qg, int S, Rng& rng) {
    std::vector<int> perm(static_cast<size_t>(M) * static_cast<size_t>(qg) * static_cast<size_t>(S));
    for (int b = 0; b < M * qg; ++b) {
        std::vector<int> p(static_cast<size_t>(S));
        for (int i = 0; i < S; ++i) p[static_cast<size_t>(i)] = i;
        std::shuffle(p.begin(), p.end(), rng);
        for (int i = 0; i < S; ++i) perm[static_cast<size_t>(b) * static_cast<size_t>(S) + static_cast<size_t>(i)] = p[static_cast<size_t>(i)];
    }
    return perm;
}

static size_t ulp_diff(float a, float b) noexcept {
    const int32_t ia = std::memcmp(&a, "\0\0\0\0", 4) == 0 ? 0 : std::bit_cast<int32_t>(a);
    const int32_t ib = std::memcmp(&b, "\0\0\0\0", 4) == 0 ? 0 : std::bit_cast<int32_t>(b);
    const int64_t ua = (ia < 0) ? -static_cast<int64_t>(ia) : static_cast<int64_t>(ia);
    const int64_t ub = (ib < 0) ? -static_cast<int64_t>(ib) : static_cast<int64_t>(ib);
    const int64_t d = ua > ub ? ua - ub : ub - ua;
    return d < 0 ? 0u : static_cast<size_t>(d);
}

}  // namespace

static void test_oracle_zero_ulp() {
    std::mt19937 rng(140u);
    size_t cases = 0, max_ulp = 0, zero_out_legacy = 0, nonfinite = 0;
    for (int M = 1; M <= 16; ++M) {
        for (int S = 2; S <= 16; ++S) {
            for (int H : {1, 16, 17, 32}) {   // q_groups = 1 (<=16 heads) and 2 (17..32), incl. ragged last group
                for (DataKind kind : {DataKind::kNormal, DataKind::kSomeEmpty, DataKind::kAllEmpty, DataKind::kExtreme, DataKind::kDegenerate}) {
                    SplitData d = make_splits(M, H, S, kind, rng);
                    std::vector<float> out_legacy(static_cast<size_t>(M) * static_cast<size_t>(H) * w::kSplitD, -12345.0f);
                    std::vector<float> out_fused(out_legacy.size(), -12345.0f);
                    o::legacy_reduce_all(d.m, d.l, d.o, M, H, S, out_legacy);
                    o::ArrivalState st;  // zero-initialised __device__ array
                    // 2 consecutive "graph replays" with different arrival orders each: invariants must hold every time.
                    for (int replay = 0; replay < 2; ++replay) {
                        std::fill(out_fused.begin(), out_fused.end(), -12345.0f);
                        const std::vector<int> perms = make_perms(M, w::q_groups_of(H), S, rng);
                        const bool inv = o::simulate_fused_launch(d.m, d.l, d.o, M, H, S, perms, st, out_fused);
                        CHECK(inv, "arrival invariant broke: M=%d H=%d S=%d kind=%d replay=%d", M, H, S, static_cast<int>(kind), replay);
                        for (int i = 0; i < w::kArrivalSlots; ++i) CHECK(st.done[i] == 0u, "counter %d not reset", i);
                        if (std::memcmp(out_legacy.data(), out_fused.data(), out_legacy.size() * sizeof(float)) != 0) {
                            size_t first = 0; size_t mx = 0;
                            for (size_t i = 0; i < out_legacy.size(); ++i) {
                                const size_t u = ulp_diff(out_legacy[i], out_fused[i]);
                                if (u != 0 && first == 0) first = i;
                                if (u > mx) mx = u;
                            }
                            CHECK(false, "0-ULP violated: M=%d H=%d S=%d kind=%d replay=%d first_idx=%zu max_ulp=%zu", M, H, S, static_cast<int>(kind), replay, first, mx);
                            max_ulp = std::max(max_ulp, mx);
                        }
                        ++cases;
                    }
                    for (float v : out_legacy) { if (v == 0.0f) ++zero_out_legacy; if (!std::isfinite(v)) ++nonfinite; }
                    (void)zero_out_legacy;
                }
            }
        }
    }
    std::printf("PASS oracle 0-ULP: %zu (M,H,S,kind,replay) cases, memcmp(legacy_reduce, fused_lastcta) == 0, max_ulp=%zu, arrival invariants 100%%, counters self-reset 100%% (nonfinite legacy outputs seen: %zu, compared bit-exactly)\n", cases, max_ulp, nonfinite);
}

static void test_oracle_live_regime_perm_exhaustive() {
    // M=12, H=16 (q_groups=1), want_s=8 (the fused target) and want_s=5 (legacy): every one of the
    // 8! = 40320 arrival orders of a single block, plus the identity order for all 12 blocks.
    std::mt19937 rng(1408u);
    for (int S : {5, 8}) {
        SplitData d = make_splits(12, 16, S, DataKind::kSomeEmpty, rng);
        std::vector<float> out_legacy(12u * 16u * w::kSplitD, 0.f);
        std::vector<float> out_fused(out_legacy.size(), 0.f);
        o::legacy_reduce_all(d.m, d.l, d.o, 12, 16, S, out_legacy);
        o::ArrivalState st;
        // All blocks in order, each with the same permutation p (covers "which CTA is last" exhaustively).
        std::vector<int> p(static_cast<size_t>(S));
        for (int i = 0; i < S; ++i) p[static_cast<size_t>(i)] = i;
        size_t n = 0;
        do {
            std::vector<int> perms;
            for (int b = 0; b < 12; ++b) perms.insert(perms.end(), p.begin(), p.end());
            std::fill(out_fused.begin(), out_fused.end(), 0.f);
            const bool inv = o::simulate_fused_launch(d.m, d.l, d.o, 12, 16, S, perms, st, out_fused);
            CHECK(inv, "S=%d perm %zu: invariant", S, n);
            CHECK(std::memcmp(out_legacy.data(), out_fused.data(), out_legacy.size() * sizeof(float)) == 0, "S=%d perm %zu: 0-ULP", S, n);
            for (int i = 0; i < w::kArrivalSlots; ++i) CHECK(st.done[i] == 0u, "S=%d perm %zu: counter %d", S, n, i);
            ++n;
        } while (std::next_permutation(p.begin(), p.end()));
        if (S == 8) CHECK(n == 40320, "8! = %zu", n);
        if (S == 5) CHECK(n == 120, "5! = %zu", n);
    }
    std::puts("PASS oracle live regime M=12 H=16: all 8! = 40320 arrival orders @ want_s=8 and all 5! = 120 @ want_s=5 -> 0-ULP vs legacy reduce, invariants hold");
}

static void test_oracle_all_empty_and_zero_valid() {
    // 0-valid splits (all l == 0, m == -FLT_MAX) -> both paths must emit exactly 0.0f; and a
    // "single valid split among empties" must equal that split's normalised accumulator.
    std::mt19937 rng(99u);
    SplitData d = make_splits(3, 16, 8, DataKind::kAllEmpty, rng);
    std::vector<float> a(3u * 16u * w::kSplitD, 7.f), b(a.size(), 7.f);
    o::legacy_reduce_all(d.m, d.l, d.o, 3, 16, 8, a);
    o::ArrivalState st;
    const std::vector<int> perms = make_perms(3, 1, 8, rng);
    CHECK(o::simulate_fused_launch(d.m, d.l, d.o, 3, 16, 8, perms, st, b), "invariant");
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, "all-empty 0-ULP");
    for (float v : a) { const uint32_t bits = std::bit_cast<uint32_t>(v); CHECK(bits == 0u, "all-empty must be +0.0f, got 0x%08x", bits); }
    // one valid split
    for (size_t r = 0; r < 3u * 16u; ++r) {
        d.m[r * 8u + 3u] = 1.25f; d.l[r * 8u + 3u] = 4.0f;
        for (int k = 0; k < w::kSplitD; ++k) d.o[(r * 8u + 3u) * w::kSplitD + static_cast<size_t>(k)] = 0.5f * static_cast<float>(k);
    }
    std::fill(a.begin(), a.end(), 7.f); std::fill(b.begin(), b.end(), 7.f);
    o::legacy_reduce_all(d.m, d.l, d.o, 3, 16, 8, a);
    CHECK(o::simulate_fused_launch(d.m, d.l, d.o, 3, 16, 8, perms, st, b), "invariant");
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, "one-valid 0-ULP");
    // out = o_d / l_tot = (sc * 0.5k) / (l * sc) with sc = exp(0) = 1, l = 4  ->  0.125 k
    CHECK(a[0] == 0.0f && a[1] == 0.125f && a[2] == 0.25f, "one-valid normalisation (o_d / l_tot): %g %g %g", a[0], a[1], a[2]);
    std::puts("PASS oracle edge: all-empty -> +0.0f both paths, one-valid split -> exact o_d/l_tot, 0-ULP");
}

// ---------------------------------------------------------------------------
// 4) Wave-141-A early-stop protocol: d_early_stop 0 -> 1 -> 0 across graph replays
// ---------------------------------------------------------------------------
static void test_early_stop_replay_protocol() {
    std::mt19937 rng(1410u);
    const float kNever = -7777.0f;
    size_t replays = 0, stopped_launches = 0, blocks_skipped = 0;
    for (int M : {1, 2, 4, 5, 12, 16}) {
        for (int S : {2, 5, 8, 16, 32, 64}) {
            if (M * 16 * S > w::kScratchSlots) continue;   // scratch bound of the audited layout
            SplitData d = make_splits(M, 16, S, DataKind::kSomeEmpty, rng);
            const size_t out_n = static_cast<size_t>(M) * 16u * w::kSplitD;
            std::vector<float> out_legacy(out_n, 0.f);
            o::legacy_reduce_all(d.m, d.l, d.o, M, 16, S, out_legacy);
            o::ArrivalState st;
            std::vector<float> out(out_n, kNever);
            const size_t nb = static_cast<size_t>(M);

            // ---- replay 1: latch clear everywhere (0) -> 0-ULP vs legacy, counter clean ----
            std::vector<int> stop0(nb * static_cast<size_t>(S), 0);
            const std::vector<int> perm1 = make_perms(M, 1, S, rng);
            o::StopLaunchResult r1 = o::simulate_fused_launch_stopped(d.m, d.l, d.o, M, 16, S, perm1, stop0, st, out);
            CHECK(r1.counter_clean, "M=%d S=%d replay1: counter not clean", M, S);
            CHECK(r1.reduced == r1.expected && r1.expected == nb, "M=%d S=%d replay1: reduced %zu/%zu", M, S, r1.reduced, r1.expected);
            CHECK(r1.last_total == nb, "M=%d S=%d replay1: last_total %zu", M, S, r1.last_total);
            CHECK(std::memcmp(out.data(), out_legacy.data(), out_n * sizeof(float)) == 0, "M=%d S=%d replay1: not 0-ULP", M, S);
            ++replays;

            // ---- replay 2: latch flips 0 -> 1 mid-launch (a random subset of CTAs sees it set) ----
            std::vector<int> stop1(nb * static_cast<size_t>(S), 0);
            size_t stopped_ctas = 0;
            for (size_t b = 0; b < nb; ++b) {
                const bool any = (b % 3) != 2;   // 2/3 of the blocks are hit by the stop
                for (int i = 0; i < S; ++i) {
                    const bool s = any && ((i + static_cast<int>(b)) % 2 == 0);
                    stop1[b * static_cast<size_t>(S) + static_cast<size_t>(i)] = s ? 1 : 0;
                    stopped_ctas += s ? 1 : 0;
                }
            }
            if (stopped_ctas > 0) {
                ++stopped_launches;
                std::fill(out.begin(), out.end(), kNever);
                const std::vector<int> perm2 = make_perms(M, 1, S, rng);
                o::StopLaunchResult r2 = o::simulate_fused_launch_stopped(d.m, d.l, d.o, M, 16, S, perm2, stop1, st, out);
                CHECK(r2.counter_clean, "M=%d S=%d replay2(stop): counter leaked -> graph replay would desync", M, S);
                CHECK(r2.last_total == nb, "M=%d S=%d replay2: last_total %zu", M, S, r2.last_total);
                CHECK(r2.reduced == r2.expected, "M=%d S=%d replay2: reduced %zu != expected %zu (stale reduce!)", M, S, r2.reduced, r2.expected);
                blocks_skipped += (nb - r2.reduced);
                // Every block with a stopped CTA must have left out_f32 completely untouched, and every
                // block without one must be bit-identical to the legacy reduce.
                for (int m = 0; m < M; ++m) {
                    bool any_stopped = false;
                    for (int i = 0; i < S; ++i) any_stopped = any_stopped || stop1[static_cast<size_t>(m) * static_cast<size_t>(S) + static_cast<size_t>(i)] != 0;
                    for (int k = 0; k < w::kSplitD * 16; ++k) {
                        const size_t idx = static_cast<size_t>(m) * 16u * w::kSplitD + static_cast<size_t>(k);
                        if (any_stopped) {
                            CHECK(std::bit_cast<uint32_t>(out[idx]) == std::bit_cast<uint32_t>(kNever),
                                  "M=%d S=%d m=%d: stopped block wrote out[%zu] (stale split reduced)", M, S, m, idx);
                        } else {
                            CHECK(std::memcmp(&out[idx], &out_legacy[idx], sizeof(float)) == 0,
                                  "M=%d S=%d m=%d: running block is not 0-ULP", M, S, m);
                        }
                    }
                }
                // Negative control: the Wave-140 protocol loses the arrival counter for this pattern.
                o::ArrivalState st_old;
                CHECK(!o::simulate_fused_launch_stopped_w140(st_old, M, 16, S, stop1),
                      "M=%d S=%d: Wave-140 protocol was expected to leak the counter", M, S);
                // ... and the Wave-140 leak is invisible only when every CTA of every block is stopped
                // (fresh state: st_old is intentionally dirty after the leak above).
                o::ArrivalState st_all;
                std::vector<int> stop_all(nb * static_cast<size_t>(S), 1);
                CHECK(o::simulate_fused_launch_stopped_w140(st_all, M, 16, S, stop_all),
                      "M=%d S=%d: fully stopped launch must be counter-clean", M, S);
            }

            // ---- replay 3: latch back to 0 -> the launch after a stop is bit-identical to legacy ----
            std::fill(out.begin(), out.end(), kNever);
            const std::vector<int> perm3 = make_perms(M, 1, S, rng);
            o::StopLaunchResult r3 = o::simulate_fused_launch_stopped(d.m, d.l, d.o, M, 16, S, perm3, stop0, st, out);
            CHECK(r3.counter_clean, "M=%d S=%d replay3: counter not clean after a stopped replay", M, S);
            CHECK(std::memcmp(out.data(), out_legacy.data(), out_n * sizeof(float)) == 0, "M=%d S=%d replay3: 0-ULP broken after a stop", M, S);
            ++replays;
        }
    }
    std::printf("PASS early-stop replay: %zu launches (0->1->0), %zu with a mid-launch stop, %zu blocks correctly skipped, counter always self-resets, Wave-140 leak reproduced as a negative control\n",
                replays, stopped_launches, blocks_skipped);
}

// ---------------------------------------------------------------------------
// 3) Source consistency guards ([C] drift protection; NOT RUN when paths are undefined)
// ---------------------------------------------------------------------------
static std::string read_file_or_empty(const std::string& path, bool& ok) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { ok = false; return {}; }
    std::stringstream ss; ss << f.rdbuf(); ok = true; return ss.str();
}

static size_t count_occurrences(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t p = text.find(needle); p != std::string::npos; p = text.find(needle, p + 1)) ++n;
    return n;
}

static void test_settings_registry_uniqueness() {
#ifndef W140A_SETTINGS_REGISTRY_PATH
    std::puts("NOT RUN settings_registry uniqueness (W140A_SETTINGS_REGISTRY_PATH undefined)");
#else
    bool ok = false;
    const std::string path = W140A_SETTINGS_REGISTRY_PATH;
    const std::string text = read_file_or_empty(path, ok);
    CHECK(ok, "cannot read %s", path.c_str());
    if (!ok) return;
    const size_t n = count_occurrences(text, "\"NEFON_B4_DSA_MQA_M12_FUSED_REDUCE\"");
    CHECK(n == 1, "NEFON_B4_DSA_MQA_M12_FUSED_REDUCE occurrences = %zu (want 1)", n);
    // The registration must be a Bool with default "0" (flag OFF -> legacy bit-identical).
    const size_t at = text.find("\"NEFON_B4_DSA_MQA_M12_FUSED_REDUCE\"");
    CHECK(at != std::string::npos && at >= 16, "key not found");
    if (at != std::string::npos) {
        const std::string head = text.substr(at >= 16 ? at - 16 : 0, at >= 16 ? 16 : at);
        CHECK(head.find("mk_bool") != std::string::npos, "not registered via mk_bool");
        const size_t dq = text.find("\"", at + 36);
        const size_t dq2 = dq == std::string::npos ? dq : text.find("\"", dq + 1);
        CHECK(dq != std::string::npos && dq2 == dq + 2 && text[dq + 1] == '0', "default is not \"0\"");
    }
    // Global duplicate scan over every mk_*("KEY" registration.
    std::set<std::string> keys;
    size_t dups = 0, total = 0;
    for (size_t p = text.find("mk_"); p != std::string::npos; p = text.find("mk_", p + 3)) {
        const size_t q = text.find("(\"", p);
        if (q == std::string::npos || q > p + 12) continue;
        const size_t e = text.find("\"", q + 2);
        if (e == std::string::npos) continue;
        const std::string key = text.substr(q + 2, e - q - 2);
        if (key.empty() || key.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != std::string::npos) continue;
        ++total;
        if (!keys.insert(key).second) { ++dups; std::fprintf(stderr, "  duplicate settings key: %s\n", key.c_str()); }
    }
    CHECK(dups == 0, "settings_registry has %zu duplicate keys", dups);
    CHECK(total > 100, "settings_registry scan found only %zu keys (pattern outdated?)", total);
    std::printf("PASS settings_registry: NEFON_B4_DSA_MQA_M12_FUSED_REDUCE x1 (mk_bool, default \"0\"), %zu keys scanned, 0 duplicates\n", total);
#endif
}

static void test_source_consistency() {
#ifndef W140A_KERNELS_CU_PATH
    std::puts("NOT RUN source consistency guards (W140A_KERNELS_CU_PATH undefined)");
#else
    bool ok = false;
    const std::string cu_path = W140A_KERNELS_CU_PATH;
    const std::string cu = read_file_or_empty(cu_path, ok);
    CHECK(ok, "cannot read %s", cu_path.c_str());
    if (!ok) return;
    // The fused kernel, its arrival global, the fence-before-atomic and the self-reset exist exactly once each.
    CHECK(count_occurrences(cu, "void dsa_sparse_mqa_k4v2_eden_d256_lastcta_fused_kernel(") == 1, "fused kernel definition count");
    CHECK(count_occurrences(cu, "__device__ uint32_t g_w140a_mqa_arr[DSA_FAST_MAX_M * 2] = {};") == 1, "arrival global definition count");
    CHECK(count_occurrences(cu, "dsa_sparse_mqa_k4v2_eden_d256_lastcta_fused_kernel<<<dim3(M, q_groups, fp.fused_want_s), 256, 0, stream>>>") == 1, "fused launch site count");
    CHECK(count_occurrences(cu, "#include \"nemochonk_w140_a_dsa_mqa_fused_reduce.hpp\"") == 1, "planner include count");
    CHECK(count_occurrences(cu, "hf::env::get(\"NEFON_B4_DSA_MQA_M12_FUSED_REDUCE\")") == 1, "env flag read count");
    // The launch site sits inside the eden_unbiased && fast_sc && want_s > 1 branch and returns before the legacy pair.
    const size_t site = cu.find("dsa_sparse_mqa_k4v2_eden_d256_lastcta_fused_kernel<<<dim3(M, q_groups, fp.fused_want_s)");
    const size_t fn = cu.find("void launch_dsa_sparse_mqa_k4v2_dpos(");
    const size_t fn_end = cu.find("void launch_dsa_sparse_mqa_k4v2_dpos_kvstash(", fn);
    CHECK(fn != std::string::npos && site > fn && site < fn_end, "fused launch site must be inside launch_dsa_sparse_mqa_k4v2_dpos");
    const size_t guard = cu.rfind("if (w140a_fused_reduce_env()) {", site);
    CHECK(guard != std::string::npos && guard < site && site - guard < 2000, "fused launch must be gated by the env flag");
    CHECK(count_occurrences(cu, "if (w140a_fused_reduce_env()) {") == 1, "env gate count");
    CHECK(count_occurrences(cu, "w140a_note_fallback(fp.reason);") == 1, "per-reason fallback census must be wired at the launch site");
    // Wave-141-A: the q_groups == 1 restriction lives in the planner now, not in the gate.
    CHECK(count_occurrences(cu, "if (w140a_fused_reduce_env() && q_groups == 1) {") == 0, "q_groups gate must have moved into solve_plan");
    CHECK(count_occurrences(cu, "g_w140a_fallback_reason[hf::nemochonk::w140a::kPlanReasonCount]{}") == 1, "fallback reason counter array");
    CHECK(count_occurrences(cu, "uint64_t w140a_dsa_mqa_fallback_reason_count(int reason) noexcept {") == 1, "fallback reason accessor");
    const size_t m1 = cu.find("if (m1_fused_w89 && M == 1 && n_heads <= 16 && q_groups == 1 &&", fn);
    CHECK(m1 != std::string::npos && m1 < guard, "M=1 fused W89 keeps priority over W140-A");
    const size_t h32 = cu.find("dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_h32_splitk_kernel<<<dim3(M, 1, want_s)", fn);
    CHECK(h32 != std::string::npos && h32 > guard, "h32 WMMA regime must come after the W140-A block");
    // Fence -> atomic -> last -> reduce -> self-reset, in this order inside the kernel body.
    const size_t k0 = cu.find("void dsa_sparse_mqa_k4v2_eden_d256_lastcta_fused_kernel(");
    const size_t k1 = cu.find("// Wave-121 Track C: FP32 LSE per (m, qh)", k0);
    CHECK(k0 != std::string::npos && k1 > k0, "kernel bounds");
    const std::string body = cu.substr(k0, k1 - k0);
    // Wave-141-A prologue: latch -> (scan+store skipped when latched) -> arrive -> self-reset -> return.
    const size_t p_latch  = body.find("if (tid == 0) s_is_last = (w141a_read_stop_latch(d_early_stop) != 0) ? 1 : 0;");
    const size_t p_stop   = body.find("if (s_is_last != 0) {");
    const size_t p_atom0  = body.find("__scoped_atomic_fetch_add(&g_w140a_mqa_arr[arr_idx_stop], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)");
    const size_t p_rst0   = body.find("__scoped_atomic_store_n(&g_w140a_mqa_arr[arr_idx_stop], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)");
    const size_t p_scan   = body.find("for (int kb = k_begin; kb < k_end; kb += 8) {");
    const size_t p_store  = body.find("const size_t slot = (static_cast<size_t>(m) * n_heads + qh0) * static_cast<size_t>(num_splits) + split_id;");
    CHECK(p_latch != std::string::npos, "no block-uniform early-stop latch in the fused kernel prologue");
    CHECK(p_latch < p_stop && p_stop < p_atom0 && p_atom0 < p_rst0, "stopped path order latch<branch<arrive<reset");
    CHECK(p_rst0 < p_scan && p_rst0 < p_store, "the stopped path must return before the KV scan and the split store");
    CHECK(count_occurrences(body, "if (tid == 0) s_is_last = (w141a_read_stop_latch(d_early_stop) != 0) ? 1 : 0;") == 1, "latch read count");
    CHECK(count_occurrences(body, "arr_idx_stop") == 5, "stopped-path arrival must use its own index const");
    CHECK(count_occurrences(body, "MEGA_EARLY_EXIT_IF_STOPPED") == 0, "the fused kernel must not early-return on the latch");
    // Arrival epilogue: fence -> atomic -> last -> acquire -> latch re-read -> reduce -> self-reset.
    const size_t a_arrive = body.find("// ---- Wave-140-A: arrival counter + last-CTA split-reduce");
    const size_t a_fence = body.find("__threadfence();", a_arrive);
    const size_t a_atom  = body.find("__scoped_atomic_fetch_add(&g_w140a_mqa_arr[arr_idx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)");
    const size_t a_last  = body.find("if (!s_is_last) return;");
    const size_t a_acq   = body.find("__scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)");
    const size_t a_stop  = body.find("if (w141a_read_stop_latch(d_early_stop) != 0) {", a_acq);
    const size_t a_red   = body.find("for (int qh = q_grp * 16; qh < qh_hi; ++qh) {");
    const size_t a_rst   = body.rfind("__scoped_atomic_store_n(&g_w140a_mqa_arr[arr_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)");
    CHECK(a_arrive != std::string::npos && a_fence != std::string::npos && a_fence != std::string::npos, "no __threadfence before the arrival atomic");
    CHECK(a_fence < a_atom && a_atom < a_last && a_last < a_acq && a_acq < a_stop && a_stop < a_red && a_red < a_rst,
          "epilogue order fence<atomic<last<acquire<latch-reread<reduce<reset");
    CHECK(count_occurrences(body, "__scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)") == 1, "acquire fence count");
    CHECK(count_occurrences(body, "if (w141a_read_stop_latch(d_early_stop) != 0) {") == 1, "post-fence latch re-read count");
    // The reduce formula is textually the legacy one (same loop order, same __expf/fmaf form).
    const std::string legacy_formula =
        "const float sc = __expf(s_m[s] - m_tot);\n            l_tot += ls * sc;\n            o_d = fmaf(sc, split_o[(base_slot + s) * D + d], o_d)";
    const std::string fused_formula =
        "const float sc = __expf(s_m[s] - m_tot);\n                l_tot += ls * sc;\n                o_d = fmaf(sc, split_o[(base_slot + s) * D + tid], o_d);";
    CHECK(count_occurrences(cu, legacy_formula) == 1, "legacy reduce formula must appear exactly once (untouched)");
    CHECK(count_occurrences(body, fused_formula) == 1, "fused epilogue must use the identical formula (tid == d)");
    // The split write slot layout of the fused kernel equals the legacy main kernel's.
    const std::string slot_expr = "const size_t slot = (static_cast<size_t>(m) * n_heads + qh0) * static_cast<size_t>(num_splits) + split_id;";
    CHECK(count_occurrences(body, slot_expr) == 1, "fused kernel split slot layout");
    CHECK(count_occurrences(cu, slot_expr) >= 2, "legacy main kernel split slot layout present");
    // Legacy kernels untouched: their definitions and the legacy reduce launch are still present.
    CHECK(count_occurrences(cu, "void dsa_mqa_split_reduce_d256_kernel(") == 1, "legacy reduce kernel");
    CHECK(count_occurrences(cu, "void dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel(") == 1, "legacy main kernel");
    CHECK(count_occurrences(cu, "void dsa_sparse_mqa_k4v2_eden_d256_m1_fused_kernel(") == 1, "legacy M=1 fused kernel");
#ifdef W140A_GRAPH_ANY_ORDER_PATH
    bool ok2 = false;
    const std::string gao_path = W140A_GRAPH_ANY_ORDER_PATH;
    const std::string gao = read_file_or_empty(gao_path, ok2);
    CHECK(ok2, "cannot read %s", gao_path.c_str());
    if (ok2) {
        const size_t k0g = gao.find("inline constexpr std::string_view kGlobalUsers[] = {");
        const size_t k1g = gao.find("};", k0g);
        CHECK(k0g != std::string::npos && k1g > k0g, "kGlobalUsers bounds");
        const std::string gu = gao.substr(k0g, k1g - k0g);
        CHECK(count_occurrences(gu, "\"dsa_sparse_mqa_k4v2_eden_d256_lastcta_fused_\"") == 1, "fused kernel must be registered in kGlobalUsers exactly once");
    }
    std::puts("PASS source consistency: kernels.cu (fused kernel, global, launch site, gating, epilogue order, identical formula, legacy untouched) + graph_any_order kGlobalUsers");
#else
    std::puts("PASS source consistency: kernels.cu (fused kernel, global, launch site, gating, epilogue order, identical formula, legacy untouched); graph_any_order NOT RUN (path undefined)");
#endif
#endif
}

int main() {
    std::printf("Wave-140-A/141-A DSA MQA fused last-CTA split-reduce CPU test\n");
    test_planner_constexpr();
    test_planner_runtime_sweep();
    test_planner_live_domain_no_fallback();
    test_oracle_zero_ulp();
    test_oracle_live_regime_perm_exhaustive();
    test_oracle_all_empty_and_zero_valid();
    test_early_stop_replay_protocol();
    test_settings_registry_uniqueness();
    test_source_consistency();
    if (g_mismatches != 0) { std::fprintf(stderr, "RESULT: FAIL (%d mismatches)\n", g_mismatches); return 1; }
    std::printf("RESULT: PASS (0 mismatches)\n");
    return 0;
}
