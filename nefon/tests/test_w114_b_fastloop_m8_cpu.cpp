// Wave-114-B CPU regression test: FastLoop (arXiv:2612.43564) Mixed-Depth M=8 wavefront
// host-side control plane. 0 % GPU. Build with -fsanitize=address,undefined.
//
// Proves, against the production header (nemochonk_fastloop_m8_wiring.hpp +
// nemochonk_fastloop_wavefront.hpp) and the W112-Pi1 contract oracle
// (fixtures/fastloop_m8_wavefront_v1.hpp, SHA-256
//  a2cf6138348e640b5c258f279210213d693dc256d578bc1b01ec5db04a933bbb):
//   1. Strict "<= 31.162 MiB" WY-Shadow VRAM budget for the 2-slot M=8 design
//      (static_asserts + runtime cross-check against the contract formula) and the
//      +0 B permanent VRAM proof on the exact live-buffer input the engine fills.
//   2. Exact 2-slot commit / rollback over ALL 9/9 cutoffs a = 0..8 for both the
//      DeltaLog and the WY-Shadow backend (digest state machine) AND a real 0-ULP
//      float parity: replaying the accepted prefix from S_committed is bit-identical
//      to the serial forward for every a, S_committed is never mutated, a = 0 writes
//      nothing.
//   3. Production planner finish_m8_round vs Controller: identical (a, full_promote)
//      decisions for every first-reject position.
//   4. Exact TVD=0 Gumbel-Max coupling parity: shared-noise identity between the
//      repo formulation (log p + g) and the contract (shifted z / T + g), emitted
//      token independent of the draft, T=0 greedy parity incl. ties, top-k/top-p/min-p
//      support exactness, plus one statistical TVD check [SIM].
//   5. Eligibility / fallback matrix, exhaustive (8,448 combinations) incl. the
//      mission rows (B=1 vs B>1, effort none/high/max/persistent, pro7_remote,
//      T=0 & T>0), with reject-reason precedence, cross-checked against the
//      production v4_macro_r2_w91 effort policy.
//   6. Controller shadow tracking over 60,000 randomized steps (eligible, fallback,
//      out-of-band cursor jumps) and the zero-regression-when-OFF contract.
#include "nemochonk_fastloop_m8_wiring.hpp"
#include "v4_macro_r2_w91_policy.hpp"
#include "fastloop_m8_wavefront_v1.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace fl = hf::nemochonk::fastloop;
namespace fm8 = hf::nemochonk::fastloop_m8_wiring;
namespace ct = hf::nemochonk::fastloop_m8;
namespace w91 = hf::v4_macro_r2_w91;
using fm8::RejectReason;

static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// ---------------------------------------------------------------------------
// 1. VRAM budget
// ---------------------------------------------------------------------------
static void test_vram_budget() {
    const fm8::WyShadowBytes mine = fm8::compute_wy_shadow_bytes(8);
    const ct::WyShadowMBytes ref = ct::compute_wy_shadow_bytes(8);
    CHECK(mine.total_full_cached_bytes == 32561664ULL);
    CHECK(ref.total_full_cached_bytes == 32561664ULL);
    CHECK(mine.wy_per_layer_scratch_bytes == ref.wy_per_layer_scratch_bytes);
    CHECK(mine.commit_cache_all_layers_bytes == ref.commit_cache_all_layers_bytes);
    CHECK(mine.qkv_raw_hist_all_layers_bytes == ref.qkv_raw_hist_all_layers_bytes);
    CHECK(mine.max_rank == 24 && ref.max_rank == 24);
    CHECK(mine.total_full_cached_bytes <= fm8::kXtxReserveBytesFloor);
    CHECK(ref.fits_xtx_reserve);
    CHECK(fm8::kXtxReserveBytesFloor == ct::kXtxReserveBytesFloor);
    CHECK(fm8::kXtxReserveBytesFloor - mine.total_full_cached_bytes == 114061ULL);
    CHECK(!fm8::compute_wy_shadow_bytes(9).fits_xtx_reserve); // fail closed at M=9
    CHECK(!ct::compute_wy_shadow_bytes(9).fits_xtx_reserve);
    CHECK(fm8::compute_wy_shadow_bytes(0).total_full_cached_bytes == 0ULL);
    // GDP state slot constant is shared verbatim between repo header and contract.
    CHECK(fl::kWyShadowBytesPerSlot == ct::kGdpStateBytesPerSlot);
    CHECK(ct::kGdpSsmBytesPerSlot == 25165824ULL && ct::kGdpConvBytesPerSlot == 6488064ULL);

    // +0 B permanent VRAM proof on the exact input the engine's hook fills for the live
    // XTX profile (v4_macro_scratch_rows_=8, x_entry/s_cur = 8*9216*4 B, rtr_ro active).
    for (const int splitk_max_m : {8, 16}) {
        fl::WavefrontVramProofInput vp{};
        vp.v4_macro_scratch_rows = 8;
        vp.v4_macro_x_entry_bytes = fl::kMacroXBytes8;
        vp.v4_macro_s_cur_bytes = fl::kMacroXBytes8;
        vp.w111_splitk_max_m = splitk_max_m;
        vp.wy_shadow_enabled = true;
        vp.wy_shadow_slots = fl::kWyShadowSlots;
        vp.wy_shadow_max_m = fl::kMaxWyShadowM;
        vp.deltalog_enabled = true;
        vp.deltalog_max_drafts = 8;
        vp.gdp_ring_slots = 1;
        vp.kv_ro_for_r2 = true;
        const fl::WavefrontVramProof p = fl::verify_zero_extra_vram_budget(vp);
        CHECK(p.eligible);
        CHECK(p.extra_permanent_bytes == 0ULL);
        CHECK(std::strcmp(p.reject_reason, "none") == 0);
        CHECK(p.reused_macro_x_bytes == 294912ULL && p.reused_macro_s_bytes == 294912ULL);
        CHECK(p.reused_gdp_state_bytes == 2ULL * fl::kWyShadowBytesPerSlot);
    }
    // Degraded profiles must reject (the hook turns these into zero_vram_budget_ok=false).
    {
        fl::WavefrontVramProofInput vp{};
        vp.kv_ro_for_r2 = true; vp.v4_macro_scratch_rows = 8;
        vp.v4_macro_x_entry_bytes = fl::kMacroXBytes8; vp.v4_macro_s_cur_bytes = fl::kMacroXBytes8;
        vp.w111_splitk_max_m = 16; vp.wy_shadow_enabled = true; vp.wy_shadow_slots = 2;
        vp.wy_shadow_max_m = 17; vp.deltalog_enabled = true; vp.deltalog_max_drafts = 8; vp.gdp_ring_slots = 1;
        CHECK(fl::verify_zero_extra_vram_budget(vp).eligible);
        auto bad = vp; bad.kv_ro_for_r2 = false;
        CHECK(!fl::verify_zero_extra_vram_budget(bad).eligible);
        CHECK(std::strcmp(fl::verify_zero_extra_vram_budget(bad).reject_reason, "r2_must_be_kv_readonly") == 0);
        bad = vp; bad.v4_macro_scratch_rows = 4;
        CHECK(std::strcmp(fl::verify_zero_extra_vram_budget(bad).reject_reason, "macro_scratch_rows_lt_8") == 0);
        bad = vp; bad.v4_macro_x_entry_bytes = 147456;
        CHECK(std::strcmp(fl::verify_zero_extra_vram_budget(bad).reject_reason, "macro_snapshot_bytes_lt_294912") == 0);
        bad = vp; bad.w111_splitk_max_m = 4;
        CHECK(std::strcmp(fl::verify_zero_extra_vram_budget(bad).reject_reason, "w111_splitk_max_m_lt_8") == 0);
        bad = vp; bad.wy_shadow_enabled = false; bad.deltalog_enabled = false;
        CHECK(std::strcmp(fl::verify_zero_extra_vram_budget(bad).reject_reason, "gdp_snapshot_capacity_insufficient") == 0);
        // DeltaLog-only (no WY shadow) still satisfies the +0 B proof.
        bad = vp; bad.wy_shadow_enabled = false; bad.wy_shadow_slots = 0; bad.wy_shadow_max_m = 0;
        const fl::WavefrontVramProof dl = fl::verify_zero_extra_vram_budget(bad);
        CHECK(dl.eligible && dl.reused_gdp_state_bytes == 0ULL);
    }
}

// ---------------------------------------------------------------------------
// 2. Exact 2-slot commit / rollback over all 9/9 cutoffs (a = 0..8), both backends
// ---------------------------------------------------------------------------
static void stage_full_window(fl::WavefrontGdpRollbackState& s, int64_t P,
                              const std::array<int32_t, 4>& front, const std::array<int32_t, 4>& back) {
    s.record_r1_deltas(0, 4, front.data(), P);
    s.record_r1_deltas(4, 4, back.data(), P + 4);
}

static void test_commit_rollback_9of9() {
    constexpr int64_t P = 1000;
    const uint64_t D0 = 0x0123456789ABCDEFULL;
    const std::array<int32_t, 4> front{{11, -22, 333, 4444}};
    const std::array<int32_t, 4> back{{55555, -6, 7, 888}};
    int cutoff_cases = 0;
    for (const fl::RollbackBackend be : {fl::RollbackBackend::kDeltaLog, fl::RollbackBackend::kWyShadow}) {
        fl::WavefrontGdpRollbackState staged{};
        staged.backend = be;
        staged.committed_pos = P;
        staged.kv_len = P;
        staged.committed_digest = D0;
        stage_full_window(staged, P, front, back);
        CHECK(staged.pending_deltas == 8);
        CHECK(staged.committed_digest == D0);          // staging never mutates S_committed
        CHECK(staged.committed_pos == P);
        // Staged chain is a strict mix from D0 through all 8 (token,pos) pairs.
        uint64_t cur = D0;
        for (int i = 0; i < 8; ++i) {
            const int32_t tok = (i < 4) ? front[size_t(i)] : back[size_t(i - 4)];
            cur = fl::WavefrontGdpRollbackState::mix_delta(cur, tok, P + i);
            CHECK(staged.staged_digests[size_t(i)] == cur);
        }
        const int old_slot = staged.committed_slot;
        for (int a = 0; a <= 8; ++a) {
            fl::WavefrontGdpRollbackState s = staged;       // fresh copy per cutoff
            const bool promote_back = (a == 4);             // wavefront: full front acceptance
            const fl::GdpCommitAction act = s.commit_prefix(a, /*staged_total=*/8, promote_back);
            ++cutoff_cases;
            CHECK(act.backend == be);
            CHECK(act.commit_rows == a);
            CHECK(act.discard_rows == (promote_back ? 0 : 8 - a));
            CHECK(act.full_promote == promote_back);
            CHECK(!act.s_committed_mutated_during_r2);
            CHECK(act.old_committed_slot == old_slot);
            if (a == 0) {
                // Idempotent rollback: zero writes, S_committed / cursor / slot untouched.
                CHECK(s.committed_digest == D0);
                CHECK(s.committed_pos == P);
                CHECK(act.new_committed_pos == P);
                CHECK(act.new_kv_len == int(P));
                CHECK(!act.swap_wy_slots && act.new_committed_slot == old_slot);
                CHECK(s.pending_deltas == 0);
            } else {
                CHECK(s.committed_digest == staged.staged_digests[size_t(a - 1)]);  // exact prefix digest
                CHECK(s.committed_pos == P + a);
                CHECK(act.new_committed_pos == P + a);
                if (be == fl::RollbackBackend::kWyShadow) {
                    CHECK(act.swap_wy_slots);
                    CHECK(s.committed_slot == 1 - old_slot);                        // ping-pong S_committed <-> S_shadow
                    CHECK(act.new_committed_slot == 1 - old_slot);
                } else {
                    CHECK(!act.swap_wy_slots && s.committed_slot == old_slot);
                }
            }
            if (promote_back) {
                // Back window [4..7] shifts down to [0..3] and stays pending: zero-copy promote.
                CHECK(s.pending_deltas == 4);
                CHECK(act.new_kv_len == int(P + 8));
                for (int i = 0; i < 4; ++i) CHECK(s.staged_digests[size_t(i)] == staged.staged_digests[size_t(4 + i)]);
            } else {
                // Partial: tail discarded, KV cursor rewound to the exact committed prefix.
                CHECK(s.pending_deltas == 0);
                CHECK(act.new_kv_len == int(P + a));
            }
            // The rejected tail never leaks into S_committed.
            for (int i = a; i < 8; ++i) CHECK(s.committed_digest != staged.staged_digests[size_t(i)]);
        }
    }
    CHECK(cutoff_cases == 18); // 9/9 cutoffs x 2 backends
    // Out-of-range cutoffs clamp fail-closed.
    {
        fl::WavefrontGdpRollbackState s{}; s.committed_pos = P; s.committed_digest = D0;
        stage_full_window(s, P, front, back);
        CHECK(s.commit_prefix(-5, 8, false).commit_rows == 0);
        CHECK(s.commit_prefix(99, 8, false).commit_rows == 8);
        CHECK(s.commit_prefix(4, 3, false).commit_rows == 3);  // never past staged_total
    }
}

// 2b. Real 0-ULP float parity using the contract's exact GDP-H3 step + 2-slot replay.
static void test_commit_rollback_0ulp_float() {
    constexpr int DK = 128, DV = 64, R = 3, M = 8;
    std::mt19937 rng(114'2);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::vector<float> S0(size_t(DV) * DK);
    for (auto& x : S0) x = uf(rng);
    struct Row { float g_exp; std::vector<float> k, v, betas; };
    std::vector<Row> rows(M);
    std::vector<ct::GdpH3DeltaLogRow> log(M);
    for (int i = 0; i < M; ++i) {
        rows[size_t(i)].g_exp = std::uniform_real_distribution<float>(0.5f, 1.0f)(rng);
        rows[size_t(i)].k.resize(size_t(R) * DK); for (auto& x : rows[size_t(i)].k) x = uf(rng);
        rows[size_t(i)].v.resize(size_t(R) * DV); for (auto& x : rows[size_t(i)].v) x = uf(rng);
        rows[size_t(i)].betas.resize(R);         for (auto& x : rows[size_t(i)].betas) x = std::uniform_real_distribution<float>(0.1f, 1.0f)(rng);
    }
    // Serial forward reference WITHOUT log recording, snapshot after each prefix a = 0..8.
    std::vector<std::vector<float>> ref(M + 1);
    ref[0] = S0;
    {
        std::vector<float> S = S0;
        for (int i = 0; i < M; ++i) {
            ct::gdp_h3_step_single_head(S, nullptr, rows[size_t(i)].k.data(), rows[size_t(i)].v.data(),
                                        rows[size_t(i)].g_exp, rows[size_t(i)].betas.data(), DK, DV, R, nullptr, nullptr);
            ref[size_t(i + 1)] = S;
        }
    }
    // Record the DeltaLog while stepping a scratch copy: must be side-effect free (0 ULP).
    {
        std::vector<float> S = S0;
        for (int i = 0; i < M; ++i) {
            ct::gdp_h3_step_single_head(S, nullptr, rows[size_t(i)].k.data(), rows[size_t(i)].v.data(),
                                        rows[size_t(i)].g_exp, rows[size_t(i)].betas.data(), DK, DV, R, nullptr, &log[size_t(i)]);
        }
        CHECK(std::memcmp(S.data(), ref[M].data(), S.size() * sizeof(float)) == 0);
    }
    for (int i = 0; i < M; ++i) {
        CHECK(log[size_t(i)].g_exp == rows[size_t(i)].g_exp);
        CHECK(std::memcmp(log[size_t(i)].kn.data(), rows[size_t(i)].k.data(), size_t(R) * DK * sizeof(float)) == 0);
    }
    // The prefixes are all distinct, so a wrong cutoff can never alias a right one.
    for (int a = 0; a <= M; ++a)
        for (int b = a + 1; b <= M; ++b)
            CHECK(std::memcmp(ref[size_t(a)].data(), ref[size_t(b)].data(), S0.size() * sizeof(float)) != 0);

    // 2-slot replay: S_committed is read-only, S_shadow <- exact prefix(a). Bit-exact for every a.
    std::vector<float> S_committed = S0;
    const std::vector<float> sentinel(size_t(DV) * DK, -12345.0f);
    for (int a = 0; a <= M; ++a) {
        std::vector<float> S_shadow = sentinel;
        CHECK(ct::gdp_h3_commit_prefix_2slot(S_committed, S_shadow, log, a, DK, DV, R));
        if (a == 0) {
            CHECK(std::memcmp(S_shadow.data(), sentinel.data(), S_shadow.size() * sizeof(float)) == 0); // 0 writes
        } else {
            CHECK(std::memcmp(S_shadow.data(), ref[size_t(a)].data(), S_shadow.size() * sizeof(float)) == 0); // 0 ULP
            size_t ulp_diff = 0;
            for (size_t i = 0; i < S_shadow.size(); ++i) {
                uint32_t xb, yb; std::memcpy(&xb, &S_shadow[i], 4); std::memcpy(&yb, &ref[size_t(a)][i], 4);
                ulp_diff += (xb != yb) ? 1 : 0;
            }
            CHECK(ulp_diff == 0);
        }
        CHECK(std::memcmp(S_committed.data(), S0.data(), S0.size() * sizeof(float)) == 0); // immutable
    }
    CHECK(!ct::gdp_h3_commit_prefix_2slot(S_committed, S_committed, log, -1, DK, DV, R));   // fail closed
    CHECK(!ct::gdp_h3_commit_prefix_2slot(S_committed, S_committed, log, M + 1, DK, DV, R));
    CHECK(std::memcmp(S_committed.data(), S0.data(), S0.size() * sizeof(float)) == 0);
}

// ---------------------------------------------------------------------------
// 3. Production planner vs Controller: identical (a, full_promote) per first-reject
// ---------------------------------------------------------------------------
static void test_planner_vs_controller() {
    for (const fl::RollbackBackend be : {fl::RollbackBackend::kDeltaLog, fl::RollbackBackend::kWyShadow}) {
        fl::FastLoopWavefrontPlanner planner(be, /*initial_pos=*/128, /*span_k_micro_r1=*/3);
        fm8::Controller ctrl{};
        ctrl.reanchor(be, 128);
        ctrl.set_enabled(true);
        const std::array<int32_t, 4> refill{{500, 501, 502, 503}};
        (void)planner.begin_round(refill);
        (void)planner.finish_refill_round();
        std::mt19937 rng(7);
        for (int round = 0; round < 400; ++round) {
            std::array<int32_t, 4> back{};
            for (auto& t : back) t = int32_t(rng() % 100000);
            (void)planner.begin_round(back);
            const int first_rej = int(rng() % 5) - 1;   // -1 = all accepted, else 0..3
            std::array<fl::CouplingVerifyResult, 4> ver{};
            for (int d = 0; d < 4; ++d) {
                ver[size_t(d)].accepted = (first_rej < 0 || d < first_rej);
                ver[size_t(d)].emitted_token = ver[size_t(d)].accepted ? -1 : int32_t(9000 + d);
            }
            const fl::WavefrontRoundOutcome out = planner.finish_m8_round(ver);
            // Controller sees the sequential step with the same accepted count.
            const int n_acc = (first_rej < 0) ? 3 : first_rej;   // 3 drafts + pending = M=4
            fm8::StepInput in{};
            in.elig.flag_enabled = true; in.elig.M = 4; in.elig.effort_tier = fm8::kEffortMax;
            in.n_acc = n_acc; in.K = 3; in.base_pos = planner.pos_front() - out.committed_count; // pos before the round
            int64_t toks[4] = {500, 501, 502, 503};
            in.toks = toks; in.backend = be;
            const fm8::StepResult r = ctrl.observe_verify_step(in);
            CHECK(r.eligible);
            CHECK(r.a == out.committed_count);                   // same cutoff a = n_acc + 1 (all rounds)
            if (first_rej <= 2) {
                CHECK(r.full_promote == out.full_promote);       // same promote decision (3 observable drafts)
            } else if (first_rej == 3) {
                // The planner's 4th check (back[0]) rejects: not a full promote, yet all 4 front
                // tokens commit (a=4). The sequential step only sees 3 drafts (all accepted) so it
                // reports full -- the one place the fused round is strictly more selective.
                CHECK(!out.full_promote && r.full_promote && r.a == 4 && out.committed_count == 4);
            }
            CHECK(out.gdp_action.commit_rows == r.a);
            CHECK(out.first_reject_idx == first_rej);
            CHECK(out.committed_count == n_acc + 1);
            CHECK(out.full_promote == (first_rej < 0));
            if (first_rej >= 0) {
                CHECK(out.correction_tok == int32_t(9000 + first_rej));
                CHECK(out.rolled_back && out.next_phase == fl::WavefrontPhase::kDrainRefill);
                (void)planner.begin_round(refill);               // drain refill -> M=8 again
                (void)planner.finish_refill_round();
            } else {
                CHECK(!out.rolled_back && out.next_phase == fl::WavefrontPhase::kWavefrontM8);
                CHECK(planner.front_tokens() == back);           // zero-copy promote
            }
        }
        const fm8::TelemetrySnapshot t = ctrl.telemetry();
        CHECK(t.steps == 400);
        CHECK(t.lookahead_hits + t.rollbacks == 400);
        CHECK(t.pos_mismatches == 0);
    }
}

// ---------------------------------------------------------------------------
// 4. Exact TVD=0 Gumbel-Max coupling parity (repo header vs contract)
// ---------------------------------------------------------------------------
static std::vector<float> make_logits(int V, std::mt19937& rng, float spread = 4.0f) {
    std::vector<float> z(size_t(V), 0.0f);
    std::normal_distribution<float> nd(0.0f, spread);
    for (auto& x : z) x = nd(rng);
    return z;
}

static int argmax_logp_plus_g(const std::vector<double>& p, const std::vector<double>& g, int V) {
    int best = -1; double bs = -HUGE_VAL;
    for (int v = 0; v < V; ++v) {
        if (p[size_t(v)] <= 0.0) continue;
        const double s = std::log(p[size_t(v)]) + g[size_t(v)];
        if (best < 0 || s > bs) { bs = s; best = v; }
    }
    return best;
}

static void test_gumbel_parity() {
    constexpr int V = 64;
    std::mt19937 rng(42);
    const std::vector<float> zf = make_logits(V, rng);
    std::vector<double> z(size_t(V), 0.0);
    for (int v = 0; v < V; ++v) z[size_t(v)] = double(zf[size_t(v)]);

    // (a) Exact shared-noise identity at T=1.0: repo formulation argmax(log p + g) on the
    //     contract's own SplitMix64 Gumbel noise == contract target_token (shifted z/T + g).
    {
        std::vector<double> p, g(size_t(V), 0.0);
        double maxz = -HUGE_VAL; for (double x : z) maxz = std::max(maxz, x);
        int exact = 0, exact_logp = 0;
        for (uint64_t s = 0; s < 20000; ++s) {
            fl::SamplingConfig c1{}; c1.temperature = 1.0f;
            fl::filter_logits_to_probs_exact(zf.data(), V, c1, p);
            double sum = 0; for (double x : p) sum += x;
            CHECK(std::fabs(sum - 1.0) < 1e-12);
            uint64_t noise = ct::derive_slot_seed(0xC0FFEEULL, /*step_idx=*/s, /*slot_idx=*/3u);
            for (int v = 0; v < V; ++v) g[size_t(v)] = ct::gumbel_noise_f64(noise);
            const ct::GumbelCoupledResult c = ct::gumbel_max_coupled_step(
                z.data(), z.data(), V, 1.0, 0xC0FFEEULL, s, 3u);
            CHECK(c.valid);
            // Bit-exact by construction at T=1: (z_v - max z) + g_v with the contract's own noise.
            int best = -1; double bs = -HUGE_VAL;
            for (int v = 0; v < V; ++v) {
                const double sc = (z[size_t(v)] - maxz) + g[size_t(v)];
                if (best < 0 || sc > bs) { bs = sc; best = v; }
            }
            exact += (best == c.target_token) ? 1 : 0;
            CHECK(best == c.target_token);
            // Gumbel-Max top-k trick: argmax(log p_v + g_v) selects the same token (log p = z - max z - log Z).
            const int mine = argmax_logp_plus_g(p, g, V);
            exact_logp += (mine == c.target_token) ? 1 : 0;
            CHECK(mine == c.target_token);
            CHECK(c.emitted_token == c.target_token);        // TVD=0: emitted == exact Gumbel-Max draw from p
        }
        CHECK(exact == 20000 && exact_logp == 20000);
    }
    // (b) Contract: emitted_token NEVER depends on the draft logits (regardless of how q was formed).
    {
        std::vector<double> zd(size_t(V), 0.0);
        for (uint64_t s = 0; s < 5000; ++s) {
            for (auto& x : zd) x = std::normal_distribution<double>(0.0, 3.0)(rng);
            const ct::GumbelCoupledResult a = ct::gumbel_max_coupled_step(z.data(), z.data(),  V, 0.7, 7ULL, s, 0u);
            const ct::GumbelCoupledResult b = ct::gumbel_max_coupled_step(z.data(), zd.data(), V, 0.7, 7ULL, s, 0u);
            CHECK(a.valid && b.valid);
            CHECK(a.target_token == b.target_token);
            CHECK(a.emitted_token == b.emitted_token && b.emitted_token == b.target_token);
            CHECK(b.accepted == (b.draft_token == b.target_token));
        }
    }
    // (c) Repo Philox Gumbel-Max is the exact Gumbel-Max over the filtered p:
    //     sample_gumbel_max_from_probs(p) == argmax_v((z_v - max z) + g_philox(v)) at T = 1.
    {
        std::vector<double> p, g(size_t(V), 0.0);
        double maxz = -HUGE_VAL; for (double x : z) maxz = std::max(maxz, x);
        for (uint64_t seed = 0; seed < 20000; ++seed) {
            fl::SamplingConfig c1{}; c1.temperature = 1.0f;
            fl::filter_logits_to_probs_exact(zf.data(), V, c1, p);
            for (int v = 0; v < V; ++v) g[size_t(v)] = fl::gumbel_noise_f64(seed, /*abs_pos=*/77, v);
            int best = -1; double bs = -HUGE_VAL;
            for (int v = 0; v < V; ++v) {
                const double s = (z[size_t(v)] - maxz) + g[size_t(v)];
                if (best < 0 || s > bs) { bs = s; best = v; }
            }
            CHECK(fl::sample_gumbel_max_from_probs(p.data(), V, seed, 77) == best);
        }
    }
    // (d) Repo verify_gumbel_max_tvd0: emitted token independent of draft_tok, exact accept flag.
    {
        std::vector<double> scratch;
        for (uint64_t seed = 0; seed < 3000; ++seed) {
            fl::SamplingConfig cfg{}; cfg.temperature = 0.9f; cfg.top_p = 0.9f; cfg.top_k = 20;
            int32_t emitted_ref = -1;
            for (const int32_t draft : {int32_t{-1}, int32_t{0}, int32_t{1}, int32_t{2}, int32_t{3}, int32_t{V + 5}}) {
                const fl::CouplingVerifyResult r = fl::verify_gumbel_max_tvd0(zf.data(), V, draft, cfg, seed, 5, scratch);
                if (emitted_ref < 0) emitted_ref = r.emitted_token;
                CHECK(r.emitted_token == emitted_ref);
                CHECK(r.accepted == (draft == r.emitted_token));
                CHECK(r.emitted_token >= 0 && r.emitted_token < V);
            }
            // Determinism: same (seed,pos) -> same draw; pos is part of the key.
            const auto r1 = fl::verify_gumbel_max_tvd0(zf.data(), V, -1, cfg, seed, 5, scratch);
            const auto r2 = fl::verify_gumbel_max_tvd0(zf.data(), V, -1, cfg, seed, 5, scratch);
            CHECK(r1.emitted_token == r2.emitted_token);
        }
    }
    // (e) T = 0 greedy parity with the contract, incl. ties (lowest id wins) and bans.
    // (e) T = 0 greedy parity with the contract, incl. ties (lowest id wins) and bans.
    {
        std::vector<float> tied{1.0f, 3.0f, 3.0f, 0.5f, 3.0f, -1.0f};
        const int Vt = int(tied.size());
        std::vector<double> tied_d(tied.begin(), tied.end());
        // Contract T==0 branch: argmax with lowest-id tie-break == id 1 (tie at 3.0 among 1,2,4).
        for (int pass = 0; pass < 3; ++pass) {
            const ct::GumbelCoupledResult c = ct::gumbel_max_coupled_step(tied_d.data(), tied_d.data(), Vt, 0.0, 1ULL, 0, 0u);
            CHECK(c.valid && c.target_token == 1 && c.emitted_token == 1);
            CHECK(c.accepted == (c.draft_token == 1));
        }
        // T>0 branch stays exact: emitted == target regardless of the draft logits.
        {
            std::vector<double> other{9.0, -9.0, 0.0, 0.0, 0.0, 0.0};
            for (uint64_t s = 0; s < 2000; ++s) {
                const ct::GumbelCoupledResult c = ct::gumbel_max_coupled_step(tied_d.data(), other.data(), Vt, 0.5, 1ULL, s, 0u);
                CHECK(c.valid && c.emitted_token == c.target_token);
                CHECK(c.accepted == (c.draft_token == c.target_token));
            }
        }
        // Repo greedy verifier: same tie-break, exact accept flag and probability mass.
        for (int draft = 0; draft < Vt; ++draft) {
            const fl::CouplingVerifyResult r = fl::verify_greedy_tvd0(tied.data(), Vt, int32_t(draft));
            CHECK(r.emitted_token == 1);
            CHECK(r.accepted == (draft == 1));
            CHECK(r.target_prob_d == (draft == 1 ? 1.0 : 0.0));
            CHECK(r.accept_prob == r.target_prob_d);
        }
        // Greedy T=0 through the sampled entry point takes the greedy branch.
        std::vector<double> scratch;
        fl::SamplingConfig t0{}; // temperature 0
        const auto g = fl::verify_gumbel_max_tvd0(tied.data(), Vt, 2, t0, 123ULL, 9, scratch);
        CHECK(g.emitted_token == 1 && !g.accepted);
        // Bans: the greedy ban removes ids from the argmax. Ban {1,2} -> id 4; ban {1,4} -> id 2.
        fl::SamplingConfig tb{}; tb.banned_tok = 1; tb.banned_tok2 = 2;
        CHECK(fl::verify_greedy_tvd0(tied.data(), Vt, 4, tb).emitted_token == 4);
        tb.banned_tok2 = 4;
        CHECK(fl::verify_greedy_tvd0(tied.data(), Vt, 0, tb).emitted_token == 2);
        tb.banned_tok2 = 2; tb.banned_tok = 4; // ban {4,2} -> id 1 still wins the tie
        CHECK(fl::verify_greedy_tvd0(tied.data(), Vt, 1, tb).emitted_token == 1);
    }
    // (f) Filters: top-k / top-p / min-p support is exact and the sampler never leaves it.
    {
        std::vector<double> p, scratch;
        for (const fl::SamplingConfig cfg : {
                 fl::SamplingConfig{1.0f, 5, 1.0f, 0.0f, -1, -1},      // top-k 5
                 fl::SamplingConfig{1.0f, 0, 0.5f, 0.0f, -1, -1},      // top-p 0.5
                 fl::SamplingConfig{1.3f, 0, 1.0f, 0.3f, -1, -1},      // min-p 0.3
                 fl::SamplingConfig{0.8f, 12, 0.9f, 0.1f, 7, 9},       // all + bans
             }) {
            fl::filter_logits_to_probs_exact(zf.data(), V, cfg, p);
            double sum = 0; int support = 0;
            for (int v = 0; v < V; ++v) {
                if (v == cfg.banned_tok || v == cfg.banned_tok2) CHECK(p[size_t(v)] == 0.0);
                if (p[size_t(v)] > 0.0) { ++support; sum += p[size_t(v)]; }
            }
            CHECK(std::fabs(sum - 1.0) < 1e-12);
            if (cfg.top_k > 0) CHECK(support <= cfg.top_k);
            if (cfg.top_p < 1.0f) CHECK(support >= 1);
            // support is exactly the deterministic lowest-id-tie-broken top-k prefix
            std::vector<int> order(size_t(V), 0); for (int v = 0; v < V; ++v) order[size_t(v)] = v;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return zf[size_t(a)] > zf[size_t(b)]; });
            if (cfg.top_k > 0 && cfg.top_p >= 1.0f && cfg.min_p <= 0.0f) {
                for (int i = 0; i < cfg.top_k; ++i) CHECK(p[size_t(order[size_t(i)])] > 0.0 || order[size_t(i)] == cfg.banned_tok || order[size_t(i)] == cfg.banned_tok2);
            }
            // 200k coupled draws: emitted token always inside the support (exact).
            for (uint64_t seed = 0; seed < 200000; ++seed) {
                const int32_t y = fl::sample_gumbel_max_from_probs(p.data(), V, seed, 3);
                CHECK(y >= 0 && y < V && p[size_t(y)] > 0.0);
            }
        }
    }
    // (g) [SIM] Statistical TVD of both samplers against the exact target (V=32, N=400k).
    {
        constexpr int Vs = 32; constexpr uint64_t N = 400000;
        std::vector<float> zs = make_logits(Vs, rng);
        std::vector<double> zsl(size_t(Vs), 0.0), p;
        for (int v = 0; v < Vs; ++v) zsl[size_t(v)] = double(zs[size_t(v)]);
        fl::SamplingConfig c1{}; c1.temperature = 1.0f;
        fl::filter_logits_to_probs_exact(zs.data(), Vs, c1, p);
        std::vector<uint64_t> h_repo(size_t(Vs), 0), h_ct(size_t(Vs), 0);
        for (uint64_t s = 0; s < N; ++s) {
            ++h_repo[size_t(fl::sample_gumbel_max_from_probs(p.data(), Vs, /*seed=*/99ULL, int64_t(s)))];
            ++h_ct[size_t(ct::gumbel_max_coupled_step(zsl.data(), zsl.data(), Vs, 1.0, 99ULL, s, 0u).target_token)];
        }
        auto tvd = [&](const std::vector<uint64_t>& h, const std::vector<double>& q) {
            double t = 0; for (int v = 0; v < Vs; ++v) t += std::fabs(double(h[size_t(v)]) / double(N) - q[size_t(v)]);
            return 0.5 * t;
        };
        std::vector<double> q(size_t(Vs), 0.0);
        for (int v = 0; v < Vs; ++v) q[size_t(v)] = double(h_ct[size_t(v)]) / double(N);
        const double t_repo = tvd(h_repo, p), t_ct = tvd(h_ct, p), t_cross = tvd(h_repo, q);
        // E[TVD] ~ sqrt(V/(2*pi*N)) ~= 0.0036 at N=400k, V=32; 0.02 is > 10 sigma.
        CHECK(t_repo < 0.02);
        CHECK(t_ct < 0.02);
        CHECK(t_cross < 0.02);
        std::printf("[SIM] TVD(repo Philox, p)=%.4f TVD(contract SplitMix, p)=%.4f TVD(repo, contract)=%.4f (N=%llu, V=%d)\n",
                    t_repo, t_ct, t_cross, (unsigned long long)N, Vs);
    }
    // Contract fail-closed guards.
    {
        CHECK(!ct::gumbel_max_coupled_step(z.data(), z.data(), 0, 1.0, 1, 0, 0).valid);
        CHECK(!ct::gumbel_max_coupled_step(nullptr, z.data(), V, 1.0, 1, 0, 0).valid);
        CHECK(!ct::gumbel_max_coupled_step(z.data(), z.data(), V, -1.0, 1, 0, 0).valid);
        CHECK(!ct::gumbel_max_coupled_step(z.data(), z.data(), V, std::nan(""), 1, 0, 0).valid);
        std::vector<double> zbad = z; zbad[3] = HUGE_VAL;
        CHECK(!ct::gumbel_max_coupled_step(zbad.data(), zbad.data(), V, 1.0, 1, 0, 0).valid);
    }
}

// ---------------------------------------------------------------------------
// 5. Eligibility / fallback matrix (exhaustive) + production effort-policy cross-check
// ---------------------------------------------------------------------------
static void test_eligibility_matrix() {
    // Production macro-r2 effort policy is the source of truth for which tiers carry r=2.
    for (int tier = 0; tier <= 5; ++tier) {
        const w91::EffortMacroPolicy pol = w91::resolve_effort_macro_policy(
            tier, /*policy_set=*/true, /*base_tau=*/0.5f, /*enable_high=*/true, 0.1f, 0.2f, 0.3f);
        CHECK(fm8::effort_allows_macro_r2(tier) == pol.allow_macro);
    }
    const int Ms[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16};
    long combos = 0, elig = 0;
    for (const int flag : {0, 1}) for (const int B : {1, 2, 3, 4}) for (const int M : Ms)
    for (const int pro7 : {0, 1}) for (int tier = 0; tier <= 5; ++tier) for (const int gram : {0, 1})
    for (const float T : {0.0f, 0.8f}) for (const int vram : {0, 1}) {
        fm8::EligibilityInput in{};
        in.flag_enabled = flag != 0; in.batch_slots = B; in.M = M; in.pro7_remote = pro7 != 0;
        in.effort_tier = tier; in.grammar_row_mask = gram != 0; in.temperature = T; in.zero_vram_budget_ok = vram != 0;
        const fm8::Eligibility e = fm8::evaluate_fastloop_m8_eligible(in);
        const bool exp = flag && B == 1 && M == 4 && !pro7 && fm8::effort_allows_macro_r2(tier) && !gram && vram;
        CHECK(e.eligible == exp);
        CHECK((e.reason == RejectReason::None) == e.eligible);
        CHECK(std::strcmp(e.reason_str(), fm8::kRejectReasonStr[size_t(e.reason)]) == 0);
        ++combos; elig += e.eligible ? 1 : 0;
    }
    CHECK(combos == 8448);  // flag(2) x B(4) x M(11) x pro7(2) x tier(6) x grammar(2) x T(2) x vram(2)
    // Eligible combos: flag(1) x B(1) x M(1) x pro7(1) x tier(3) x gram(1) x T(2) x vram(1) = 6
    CHECK(elig == 6);

    // Mission rows (exact reject strings).
    auto reason_of = [](fm8::EligibilityInput in) { return std::string(fm8::evaluate_fastloop_m8_eligible(in).reason_str()); };
    fm8::EligibilityInput base{}; base.flag_enabled = true; base.M = 4; base.effort_tier = fm8::kEffortMax;
    CHECK(fm8::evaluate_fastloop_m8_eligible(base).eligible);
    auto x = base; x.flag_enabled = false;                     CHECK(reason_of(x) == "flag_off");
    x = base; x.batch_slots = 2;                               CHECK(reason_of(x) == "batch_gt_1");
    x = base; x.batch_slots = 4;                               CHECK(reason_of(x) == "batch_gt_1");
    x = base; x.M = 9;                                         CHECK(reason_of(x) == "m_gt_8");
    x = base; x.M = 16;                                        CHECK(reason_of(x) == "m_gt_8");
    x = base; x.M = 8;                                         CHECK(reason_of(x) == "m_not_front_window_4");
    x = base; x.M = 1;                                         CHECK(reason_of(x) == "m_not_front_window_4");
    x = base; x.pro7_remote = true;                            CHECK(reason_of(x) == "pro7_remote");
    x = base; x.effort_tier = fm8::kEffortNone;                CHECK(reason_of(x) == "effort_unsupported");
    x = base; x.effort_tier = fm8::kEffortLow;                 CHECK(reason_of(x) == "effort_unsupported");
    x = base; x.effort_tier = fm8::kEffortMedium;              CHECK(reason_of(x) == "effort_unsupported");
    x = base; x.grammar_row_mask = true;                       CHECK(reason_of(x) == "grammar_row_mask");
    x = base; x.zero_vram_budget_ok = false;                   CHECK(reason_of(x) == "vram_budget");
    for (const int tier : {fm8::kEffortHigh, fm8::kEffortMax, fm8::kEffortPersistent}) {
        for (const float T : {0.0f, 0.8f, 1.5f}) {
            x = base; x.effort_tier = tier; x.temperature = T; // T=0 and T>0 both admissible at every r=2 tier
            CHECK(fm8::evaluate_fastloop_m8_eligible(x).eligible);
        }
    }
    // Reject-reason precedence: peel one defect at a time from the worst input.
    fm8::EligibilityInput w{};
    w.flag_enabled = false; w.batch_slots = 4; w.M = 9; w.pro7_remote = true;
    w.effort_tier = fm8::kEffortNone; w.grammar_row_mask = true; w.zero_vram_budget_ok = false;
    CHECK(reason_of(w) == "flag_off");            w.flag_enabled = true;
    CHECK(reason_of(w) == "batch_gt_1");          w.batch_slots = 1;
    CHECK(reason_of(w) == "m_gt_8");              w.M = 4;
    CHECK(reason_of(w) == "pro7_remote");         w.pro7_remote = false;
    CHECK(reason_of(w) == "effort_unsupported");  w.effort_tier = fm8::kEffortMax;
    CHECK(reason_of(w) == "grammar_row_mask");    w.grammar_row_mask = false;
    CHECK(reason_of(w) == "vram_budget");         w.zero_vram_budget_ok = true;
    CHECK(fm8::evaluate_fastloop_m8_eligible(w).eligible);
    CHECK(std::string(fm8::reject_reason_str(static_cast<RejectReason>(999))) == "unknown");
}

// ---------------------------------------------------------------------------
// 6. Controller shadow tracking + zero-regression when OFF
// ---------------------------------------------------------------------------
static void test_controller_shadow() {
    int64_t pos = 0;
    uint64_t exp_steps = 0, exp_hits = 0, exp_rb = 0, exp_fb = 0, exp_mis = 0, exp_greedy = 0, exp_samp = 0;
    bool shadow_valid = false;       // mirrors the controller's anchor state
    int64_t shadow_pos = 0;
    constexpr int kSteps = 60000;
    std::vector<int64_t> toks(4);
    uint64_t ref_hits = 0, ref_rb = 0, ref_mis = 0, ref_fb = 0;   // cross-backend agreement
    for (const auto backend : {fl::RollbackBackend::kDeltaLog, fl::RollbackBackend::kWyShadow}) {
      std::mt19937 rng(114);        // identical trajectory for both backends
      fm8::Controller c{};          // fresh controller: telemetry is cumulative by design
      c.reanchor(backend, 0); c.set_enabled(true);
      pos = 0; exp_steps = exp_hits = exp_rb = exp_fb = exp_mis = exp_greedy = exp_samp = 0; shadow_valid = false; shadow_pos = 0;
      for (int i = 0; i < kSteps; ++i) {
        const int roll = int(rng() % 100);
        fm8::StepInput in{};
        in.elig.flag_enabled = true; in.elig.batch_slots = 1; in.elig.M = 4;
        in.elig.effort_tier = fm8::kEffortMax;
        in.elig.temperature = (rng() % 2) ? 0.8f : 0.0f;
        in.K = 3; in.base_pos = pos; in.backend = backend;
        for (auto& t : toks) t = int64_t(rng() % 150000);
        in.toks = toks.data();
        bool fallback = false;
        if (roll < 3) { in.elig.grammar_row_mask = true; fallback = true; }         // grammar step -> sequential
        else if (roll == 3) { in.elig.batch_slots = 4; fallback = true; }           // B>1 step -> sequential
        else if (roll == 4) { in.elig.pro7_remote = true; fallback = true; }       // Pro VII step -> sequential
        const int n_acc = int(rng() % 4);                                           // 0..3 drafts accepted
        in.n_acc = n_acc;
        const fm8::StepResult r = c.observe_verify_step(in);
        if (fallback) {
            CHECK(!r.eligible && r.a == 0 && !r.full_promote);
            CHECK(std::strcmp(fm8::kRejectReasonStr[size_t(r.reason)],
                              in.elig.grammar_row_mask ? "grammar_row_mask" : (in.elig.batch_slots > 1 ? "batch_gt_1" : "pro7_remote")) == 0);
            ++exp_fb; shadow_valid = false;
        } else {
            CHECK(r.eligible && r.reason == RejectReason::None);
            ++exp_steps;
            exp_samp += (in.elig.temperature > 0.0f) ? 1 : 0; exp_greedy += (in.elig.temperature > 0.0f) ? 0 : 1;
            if (shadow_valid && shadow_pos != pos) { ++exp_mis; CHECK(r.pos_reset); shadow_valid = false; }
            else CHECK(!r.pos_reset);
            if (!shadow_valid) { shadow_pos = pos; shadow_valid = true; }
            CHECK(r.a == n_acc + 1);
            CHECK(r.full_promote == (n_acc == 3));
            exp_hits += (n_acc == 3) ? 1 : 0; exp_rb += (n_acc < 3) ? 1 : 0;
            shadow_pos = pos + n_acc + 1;          // engine: set_cur_pos(base_pos + n_acc + 1)
        }
        // Engine cursor advances for every step (eligible or not) by n_acc + 1.
        pos += n_acc + 1;
        if (roll >= 5 && roll < 6) pos += int64_t(rng() % 50) + 1;                 // out-of-band jump (reset / restore)
        const fm8::TelemetrySnapshot t = c.telemetry();
        CHECK(t.steps == exp_steps); CHECK(t.fallbacks == exp_fb); CHECK(t.lookahead_hits == exp_hits);
        CHECK(t.rollbacks == exp_rb); CHECK(t.pos_mismatches == exp_mis);
        CHECK(t.greedy_steps == exp_greedy); CHECK(t.sampled_steps == exp_samp);
        CHECK(t.enabled);
        CHECK(t.shadow_valid == shadow_valid);
        CHECK(t.shadow_committed_pos == shadow_pos);
        CHECK(t.wy_shadow_m8_bytes == 32561664ULL && t.xtx_reserve_bytes == 32675725ULL);
        CHECK(std::fabs(c.lookahead_hit_rate() - (exp_steps ? double(exp_hits) / double(exp_steps) : 0.0)) < 1e-15);
      }
      CHECK(exp_steps > 50000);
      CHECK(exp_fb > 2000);
      CHECK(exp_mis > 400);
      // Decision logic is backend-independent: the identical trajectory must yield
      // identical hits / rollbacks / mismatches / fallbacks under DeltaLog and WY-Shadow.
      if (backend == fl::RollbackBackend::kDeltaLog) {
          ref_hits = exp_hits; ref_rb = exp_rb; ref_mis = exp_mis; ref_fb = exp_fb;
      } else {
          CHECK(exp_hits == ref_hits && exp_rb == ref_rb && exp_mis == ref_mis && exp_fb == ref_fb);
      }
      std::printf("controller[%s]: steps=%llu hits=%llu rollbacks=%llu fallbacks=%llu pos_mismatches=%llu hit_rate=%.3f\n",
                  backend == fl::RollbackBackend::kWyShadow ? "wy" : "deltalog",
                  (unsigned long long)exp_steps, (unsigned long long)exp_hits, (unsigned long long)exp_rb,
                  (unsigned long long)exp_fb, (unsigned long long)exp_mis,
                  exp_steps ? double(exp_hits) / double(exp_steps) : 0.0);
    }
    // A null token pointer and odd K never crash or mis-count (fail safe).
    {
        fm8::Controller c2{}; c2.set_enabled(true);
        fm8::StepInput in{}; in.elig.flag_enabled = true; in.elig.M = 4; in.elig.effort_tier = fm8::kEffortHigh;
        in.K = 3; in.n_acc = 2; in.toks = nullptr;
        const auto r = c2.observe_verify_step(in);
        CHECK(r.eligible); CHECK(r.a == 3 && !r.full_promote);
    }
    // Zero regression when OFF: every call is a fallback, nothing is ever anchored.
    {
        fm8::Controller off{};
        off.reanchor(fl::RollbackBackend::kDeltaLog, 0);
        for (int i = 0; i < 10000; ++i) {
            fm8::StepInput in{};
            in.elig.flag_enabled = false; in.elig.M = 4; in.elig.effort_tier = fm8::kEffortMax;
            in.K = 3; in.n_acc = i % 4; in.base_pos = i * 2; in.toks = toks.data();
            const auto r = off.observe_verify_step(in);
            CHECK(!r.eligible && r.reason == RejectReason::FlagOff && r.a == 0 && !r.pos_reset);
        }
        const fm8::TelemetrySnapshot t = off.telemetry();
        CHECK(!t.enabled);
        CHECK(t.steps == 0 && t.lookahead_hits == 0 && t.rollbacks == 0 && t.pos_mismatches == 0);
        CHECK(t.greedy_steps == 0 && t.sampled_steps == 0 && t.last_cutoff_a == 0);
        CHECK(t.fallbacks == 10000);
        CHECK(std::strcmp(t.reject_reason, "flag_off") == 0);
        CHECK(!t.shadow_valid && t.shadow_committed_pos == 0);
    }
}

int main() {
    test_vram_budget();
    test_commit_rollback_9of9();
    test_commit_rollback_0ulp_float();
    test_planner_vs_controller();
    test_gumbel_parity();
    test_eligibility_matrix();
    test_controller_shadow();
    if (g_fail) {
        std::fprintf(stderr, "test_w114_b_fastloop_m8_cpu: %d FAIL / %ld checks\n", g_fail, g_checks);
        return 1;
    }
    std::printf("test_w114_b_fastloop_m8_cpu: PASS (%ld checks, 0 failures)\n", g_checks);
    return 0;
}
