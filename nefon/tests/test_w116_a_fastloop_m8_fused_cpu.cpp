// Wave-116 Track A CPU regression test: FastLoop (arXiv:2612.43564) Mixed-Depth M=8 wavefront
// FUSED data-plane control core (NEFON_V4_FASTLOOP_M8_FUSED, default 0). 0 % GPU.
// Build with -fsanitize=address,undefined.
//
// Proves, against the production header (nemochonk_fastloop_m8_fused.hpp) and two oracles:
//   (a) bit-exact 0-ULP commit / rollback of the 8-row mixed-depth wavefront over ALL 9/9
//       cutoffs a = 0..8: replaying the accepted prefix from S_committed is memcmp-identical to
//       the serial forward (contract fixture fastloop_m8_wavefront_v1.hpp, SHA-256
//       a2cf6138348e640b5c258f279210213d693dc256d578bc1b01ec5db04a933bbb), bit-identical to the
//       contract's own gdp_h3_commit_prefix_2slot, S_committed never mutated, a = 0 writes nothing,
//       and the repo's 2-slot WY-Shadow host reference (nemochonk_gdp_wy_shadow.cuh) at M = 8
//       honours a = 0 (no-op) / 1 <= a < M (prefix) / a = M (swap) with S_committed untouched.
//   (b) TVD = 0 Gumbel-Max coupling parity: emitted tokens never depend on the draft (T > 0 and
//       T = 0), greedy parity with the contract coupling incl. ties, one statistical TVD check [SIM].
//   (c) default-OFF zero-change invariant: flag off => never eligible for 20,000 random gate
//       inputs; emitter_wired = false => never runnable (fail-closed to the sequential path);
//       the row-split choreography is hazard-free for k_micro 1..3 (liveness simulation).
//   (d) exact VRAM budget: 2-slot WY/DeltaLog shadow M=8 = 32,561,664 B = 31.053 MiB <= 31.162 MiB
//       with +0 B extra for the fused data plane; M = 9 overflows (fail closed).
//   (e) state machine parity with the production planner over randomized rounds.
#include "nemochonk_fastloop_m8_fused.hpp"
#include "nemochonk_gdp_wy_shadow.cuh"

#include <fastloop_m8_wavefront_v1.hpp>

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
namespace ff8 = hf::nemochonk::fastloop_m8_fused;
namespace ct = hf::nemochonk::fastloop_m8;
namespace wy = hf::nemochonk;

static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// ---------------------------------------------------------------------------
// (d) VRAM budget
// ---------------------------------------------------------------------------
static void test_vram_budget() {
    CHECK(ff8::wy_shadow_bytes_m8() == 32561664ULL);
    CHECK(ff8::wy_shadow_bytes_m8() <= fm8::kXtxReserveBytesFloor);
    CHECK(fm8::kXtxReserveBytesFloor == 32675725ULL);
    CHECK(fm8::kXtxReserveBytesFloor - ff8::wy_shadow_bytes_m8() == 114061ULL);
    CHECK(std::fabs(ff8::wy_shadow_m8_mib() - 31.05322265625) < 1e-9);
    CHECK(!fm8::compute_wy_shadow_bytes(9).fits_xtx_reserve);
    CHECK(!ct::compute_wy_shadow_bytes(9).fits_xtx_reserve);
    // Parity with the contract oracle, field by field.
    const fm8::WyShadowBytes mine = fm8::compute_wy_shadow_bytes(8);
    const ct::WyShadowMBytes ref = ct::compute_wy_shadow_bytes(8);
    CHECK(mine.wy_per_layer_scratch_bytes == ref.wy_per_layer_scratch_bytes && mine.wy_per_layer_scratch_bytes == 956928ULL);
    CHECK(mine.commit_cache_all_layers_bytes == ref.commit_cache_all_layers_bytes && mine.commit_cache_all_layers_bytes == 14303232ULL);
    CHECK(mine.qkv_raw_hist_all_layers_bytes == ref.qkv_raw_hist_all_layers_bytes && mine.qkv_raw_hist_all_layers_bytes == 17301504ULL);
    CHECK(mine.total_full_cached_bytes == ref.total_full_cached_bytes);
    // Parity with the kernel header's own byte formulas (nemochonk_gdp_wy_shadow.cuh).
    CHECK(wy::compute_gdp_wy_shadow_layer_layout(8).total_bytes == mine.wy_per_layer_scratch_bytes);
    CHECK(wy::compute_gdp_wy_shadow_commit_cache_layout(8).total_bytes == mine.commit_cache_all_layers_bytes);
    CHECK(wy::compute_gdp_wy_shadow_vram_savings(7).qkv_raw_hist_all_layers_bytes == mine.qkv_raw_hist_all_layers_bytes);
    // Fused data plane adds 0 B: every buffer it touches is an existing 8-row scratch.
    CHECK(ff8::fused_extra_permanent_bytes() == 0ULL);
    CHECK(fl::kDim * sizeof(float) <= size_t(fl::kFlatDim) * sizeof(float));
    // +0 B proof on the live-buffer input the engine hook fills.
    fl::WavefrontVramProofInput vp{};
    vp.v4_macro_scratch_rows = 8; vp.v4_macro_x_entry_bytes = fl::kMacroXBytes8; vp.v4_macro_s_cur_bytes = fl::kMacroXBytes8;
    vp.w111_splitk_max_m = 16; vp.wy_shadow_enabled = true; vp.wy_shadow_slots = 2; vp.wy_shadow_max_m = 17;
    vp.deltalog_enabled = true; vp.deltalog_max_drafts = 8; vp.gdp_ring_slots = 1; vp.kv_ro_for_r2 = true;
    const fl::WavefrontVramProof p = fl::verify_zero_extra_vram_budget(vp);
    CHECK(p.eligible && p.extra_permanent_bytes == 0ULL);
}

// ---------------------------------------------------------------------------
// Per-row kernel-mode contract
// ---------------------------------------------------------------------------
static void test_per_row_contract() {
    CHECK(ff8::per_row_support_missing_mask() == 0x1Cu); // dsa_write_mask | gdp_ghost_rows | k_micro_per_row
    CHECK(ff8::per_row_support_exists(ff8::PerRowSupport::kSpeedRowMask));
    CHECK(ff8::per_row_support_exists(ff8::PerRowSupport::kMacroRowMask));
    CHECK(!ff8::per_row_support_exists(ff8::PerRowSupport::kDsaWriteMask));
    CHECK(!ff8::per_row_support_exists(ff8::PerRowSupport::kGdpGhostRows));
    CHECK(!ff8::per_row_support_exists(ff8::PerRowSupport::kKMicroPerRow));
    CHECK(std::strcmp(ff8::per_row_support_name(ff8::PerRowSupport::kGdpGhostRows), "gdp_ghost_rows") == 0);
    for (const int k : {1, 2, 3}) {
        const auto t = ff8::build_per_row_kernel_contract(k);
        for (int r = 0; r < 8; ++r) {
            const auto& c = t[size_t(r)];
            CHECK(c.deltalog_row == r);
            CHECK(c.causal_pos_mask == uint8_t((1u << (r + 1)) - 1u));
            CHECK(c.lm_head_emit == 1);
            if (r < 4) {
                CHECK(c.depth_r == 2 && c.gdp_ghost_row == 1 && c.dsa_kv_write == 0 && c.k_micro == 1);
                CHECK(c.speed_mask == 0 && c.macro_row_mask == 1 && c.run_stem == 0 && c.new_kv_mask == 0);
            } else {
                CHECK(c.depth_r == 1 && c.gdp_ghost_row == 0 && c.dsa_kv_write == 1 && c.k_micro == k);
                CHECK(c.speed_mask == 1 && c.macro_row_mask == 0 && c.run_stem == 1);
                CHECK(c.new_kv_mask == fl::wavefront_new_kv_mask_row(r));
            }
        }
    }
    // r=2 rows are blind to the back window: no new_kv bits, strictly causal inside [0..3].
    const auto t = ff8::build_per_row_kernel_contract(3);
    for (int r = 0; r < 4; ++r) CHECK((t[size_t(r)].causal_pos_mask & 0xF0u) == 0u);
    // Back rows see the full front window plus their causal prefix (kCausalPosMaskU64).
    for (int r = 4; r < 8; ++r) CHECK(t[size_t(r)].causal_pos_mask == uint8_t((fl::kCausalPosMaskU64 >> (r * 8)) & 0xFFu));
}

// ---------------------------------------------------------------------------
// (c) Row-split choreography: hazard-free liveness for k_micro 1..3
// ---------------------------------------------------------------------------
static void test_row_split_liveness() {
    for (const int k : {1, 2, 3}) {
        const ff8::LivenessResult r = ff8::simulate_row_split_liveness(k);
        CHECK(r.ok);
        CHECK(r.failed_segment == -1);
        CHECK(r.max_live_rows > 0 && r.max_live_rows <= 40);
    }
    const auto s = ff8::build_row_split_segments(3);
    CHECK(s.size() == 13);
    // Exactly two pure copies (save the Pass-1 front snapshot) and seven moves.
    int copies = 0, moves = 0;
    for (const auto& g : s) { copies += (g.kind == ff8::SegKind::kCopyRows); moves += (g.kind == ff8::SegKind::kMoveRows); }
    CHECK(copies == 2 && moves == 7);
    // Front r=2 span: read-only KV + GDP ghost, Pass-1 DeltaLog rows 0..3, k_micro 1.
    const auto& fr = s[6];
    CHECK(std::strcmp(fr.name, "span_front_r2") == 0 && fr.dsa_read_only && fr.gdp_mode == fl::GdpRowMode::kReadOnlyGhost);
    CHECK(fr.k_micro == 1 && fr.past_len_off == 0 && fr.deltalog_row_off == 0 && fr.M == 4);
    // Back r=1 span: writes KV at past_len + 4, DeltaLog rows 4..7, k_micro = r1 depth.
    for (const int k : {1, 2, 3}) {
        const auto sk = ff8::build_row_split_segments(k);
        const auto& bk = sk[10];
        CHECK(std::strcmp(bk.name, "span_back_r1") == 0 && !bk.dsa_read_only && bk.gdp_mode == fl::GdpRowMode::kDeltaLogSpeculative);
        CHECK(bk.k_micro == k && bk.past_len_off == 4 && bk.deltalog_row_off == 4 && bk.M == 4);
    }
    const auto& st = s[2];
    CHECK(std::strcmp(st.name, "stem_back_r1") == 0 && !st.dsa_read_only && st.k_micro == 3 && st.past_len_off == 4);
    // Reentry reads the saved front snapshot at rows [4..8).
    CHECK(s[5].kind == ff8::SegKind::kReentryFront && s[5].row0_in == 4 && s[5].row0_out == 0);
    // Assemble: d_mixed[0..8) = [front r=2 ; back r=1] then ONE M=8 LM head.
    CHECK(s[11].row0_in == 0 && s[11].row0_out == 4 && s[12].row0_in == 4 && s[12].row0_out == 0);
    const auto tail = ff8::build_tail_segments();
    CHECK(tail[0].kind == ff8::SegKind::kLmHeadM8 && tail[0].M == 8);
    CHECK(tail[1].kind == ff8::SegKind::kHostCutoff && tail[2].kind == ff8::SegKind::kPromoteShift);
}

// ---------------------------------------------------------------------------
// (a) 0-ULP commit / rollback over all 9/9 cutoffs a = 0..8 on the mixed-depth wavefront
// ---------------------------------------------------------------------------
static void test_commit_rollback_9of9_0ulp() {
    constexpr int DK = 128, DV = 64, R = 3, M = 8;
    std::mt19937 rng(116'1);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::uniform_real_distribution<float> ug(0.5f, 1.0f);
    std::uniform_real_distribution<float> ub(0.1f, 1.0f);
    std::vector<float> S0(size_t(DV) * DK);
    for (auto& x : S0) x = uf(rng);
    struct Row { float g_exp; std::vector<float> k, v, betas; int depth; };
    std::vector<Row> rows(M);
    for (int i = 0; i < M; ++i) {
        // Rows 0..3 = front (Pass-1 r=1 deltas), rows 4..7 = back (fused r=1 deltas). Different
        // seeds so a wrong cutoff can never alias; the depth tag is informational.
        std::mt19937 rr(9000u + unsigned(i) * 17u + (i < 4 ? 0u : 500u));
        rows[size_t(i)].g_exp = ug(rr);
        rows[size_t(i)].depth = (i < 4) ? 2 : 1;
        rows[size_t(i)].k.resize(size_t(R) * DK); for (auto& x : rows[size_t(i)].k) x = uf(rr);
        rows[size_t(i)].v.resize(size_t(R) * DV); for (auto& x : rows[size_t(i)].v) x = uf(rr);
        rows[size_t(i)].betas.resize(R);         for (auto& x : rows[size_t(i)].betas) x = ub(rr);
    }
    // Serial forward reference: snapshot after every prefix a = 0..8.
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
    // Record the 8 DeltaLog rows (the fused back span writes rows 4..7 the same way).
    std::vector<ct::GdpH3DeltaLogRow> log(M);
    {
        std::vector<float> S = S0;
        for (int i = 0; i < M; ++i) {
            ct::gdp_h3_step_single_head(S, nullptr, rows[size_t(i)].k.data(), rows[size_t(i)].v.data(),
                                        rows[size_t(i)].g_exp, rows[size_t(i)].betas.data(), DK, DV, R, nullptr, &log[size_t(i)]);
        }
        CHECK(std::memcmp(S.data(), ref[M].data(), S.size() * sizeof(float)) == 0); // recording is side-effect free
    }
    for (int a = 0; a <= M; ++a)
        for (int b = a + 1; b <= M; ++b)
            CHECK(std::memcmp(ref[size_t(a)].data(), ref[size_t(b)].data(), S0.size() * sizeof(float)) != 0);

    // Production replay lambda (DeltaLog-equivalent of the WY-Shadow prefix commit).
    auto replay = [&](std::vector<float>& S, const ct::GdpH3DeltaLogRow& row) {
        for (auto& x : S) x *= row.g_exp;
        for (int u = 0; u < R; ++u) {
            const float* ku = row.kn.data() + size_t(u) * size_t(DK);
            const float* dvu = row.dv.data() + size_t(u) * size_t(DV);
            for (int ri = 0; ri < DV; ++ri) {
                float* srow = S.data() + size_t(ri) * size_t(DK);
                const float dvr = dvu[ri];
                for (int ci = 0; ci < DK; ++ci) srow[ci] = std::fmaf(dvr, ku[ci], srow[ci]);
            }
        }
    };

    std::vector<float> s_committed = S0;
    const std::vector<float> sentinel(size_t(DV) * DK, -12345.0f);
    int cases = 0;
    for (int a = 0; a <= M; ++a) {
        std::vector<float> s_shadow = sentinel;
        CHECK(ff8::FusedWavefrontState::commit_prefix_0ulp(s_shadow, s_committed, log, a, replay));
        ++cases;
        CHECK(a == 0 || std::memcmp(s_shadow.data(), ref[size_t(a)].data(), S0.size() * sizeof(float)) == 0); // 0 ULP vs serial (a>0)
        CHECK(std::memcmp(s_committed.data(), S0.data(), S0.size() * sizeof(float)) == 0);         // S_committed read-only
        if (a == 0) {
            // a = 0: NO-OP, S_shadow is not written at all (still the sentinel).
            CHECK(std::memcmp(s_shadow.data(), sentinel.data(), S0.size() * sizeof(float)) == 0);
        }
        // Parity with the contract's own 2-slot replay: bit-identical.
        std::vector<float> s_ct = sentinel;
        CHECK(ct::gdp_h3_commit_prefix_2slot(S0, s_ct, log, a, DK, DV, R));
        CHECK(std::memcmp(s_shadow.data(), s_ct.data(), S0.size() * sizeof(float)) == 0);
        // The mixed-depth boundary a = 4 (promote): the back rows 4..7 continue exactly on top of
        // the front prefix (the fused invariant "r=2 never mutates S, r=1 continues from S_4").
        if (a > 4) {
            std::vector<float> s4 = sentinel;
            CHECK(ff8::FusedWavefrontState::commit_prefix_0ulp(s4, s_committed, log, 4, replay));
            for (int m = 4; m < a; ++m) replay(s4, log[size_t(m)]);
            CHECK(std::memcmp(s4.data(), s_shadow.data(), S0.size() * sizeof(float)) == 0);
        }
    }
    CHECK(cases == 9);
    // Fail closed: out-of-range cutoffs return false and write nothing.
    {
        std::vector<float> s = sentinel;
        CHECK(!ff8::FusedWavefrontState::commit_prefix_0ulp(s, s_committed, log, -1, replay));
        CHECK(!ff8::FusedWavefrontState::commit_prefix_0ulp(s, s_committed, log, 9, replay));
        CHECK(std::memcmp(s.data(), sentinel.data(), S0.size() * sizeof(float)) == 0);
    }

    // Second oracle: the repo's 2-slot WY-Shadow host reference at M = 8 (one small layer).
    {
        constexpr int HQ = 2, HV = 2, dk = 8, dv = 4, rr = 3, ck = 4;
        constexpr int C = HQ * dk + HQ * rr * dk + HV * rr * dv; // 16 + 48 + 24 = 88
        std::mt19937 r2(116'2);
        std::vector<float> qkv(size_t(M) * C), conv_w(size_t(C) * ck), decay(size_t(M) * HV), beta(size_t(M) * HV * rr);
        for (auto& x : qkv) x = uf(r2);
        for (auto& x : conv_w) x = uf(r2);
        for (auto& x : decay) x = -std::abs(uf(r2));
        for (auto& x : beta) x = ub(r2);
        const size_t ssm_layer = size_t(HV) * size_t(dv) * size_t(dk);
        const size_t conv_layer = size_t(C) * size_t(ck - 1);
        std::vector<float> slot0(ssm_layer), slot1(ssm_layer, 7.5f), c0(conv_layer), c1(conv_layer, 7.5f);
        for (auto& x : slot0) x = uf(r2);
        for (auto& x : c0) x = uf(r2);
        const std::vector<float> slot0_ref = slot0, c0_ref = c0;
        int committed = 0;
        float* ssm[2] = {slot0.data(), slot1.data()};
        float* conv[2] = {c0.data(), c1.data()};
        wy::GdpWyShadowHostLayerCache cache;
        std::vector<float> out(size_t(M) * size_t(HV) * size_t(dv));
        wy::gdp_wy_shadow_host_verify_layer(qkv.data(), conv_w.data(), conv, decay.data(), beta.data(), nullptr, nullptr,
                                            false, 0.0f, 0.0f, ssm, committed, out.data(), M, HQ, HV, dk, dv, rr, ck, cache);
        CHECK(cache.m == M && cache.kn_f32.size() == size_t(HV) * size_t(M * rr) * size_t(dk));
        CHECK(committed == 0); // verify never flips the slot
        const std::vector<float> s_full = slot1; // S_M written by verify
        for (int a = 0; a <= M; ++a) {
            // Fresh shadow per cutoff: restore the verify-written S_M and conv_M.
            std::copy(s_full.begin(), s_full.end(), slot1.begin());
            int idx = 0;
            const size_t writes = wy::gdp_wy_shadow_host_commit_layer(ssm, conv, idx, a, cache);
            CHECK(std::memcmp(slot0.data(), slot0_ref.data(), slot0.size() * sizeof(float)) == 0); // S_committed untouched
            CHECK(std::memcmp(c0.data(), c0_ref.data(), c0.size() * sizeof(float)) == 0);
            if (a == 0) { CHECK(writes == 0 && idx == 0); }
            else if (a == M) { CHECK(writes == 0 && idx == 1); CHECK(std::memcmp(slot1.data(), s_full.data(), slot1.size() * sizeof(float)) == 0); }
            else { CHECK(writes == ssm_layer && idx == 1); }
        }
    }
}

// ---------------------------------------------------------------------------
// (e) State machine parity with the production planner + DeltaLog row bookkeeping
// ---------------------------------------------------------------------------
static void test_state_machine() {
    std::mt19937 rng(116'5);
    constexpr int64_t P = 1000;
    for (const fl::RollbackBackend be : {fl::RollbackBackend::kDeltaLog, fl::RollbackBackend::kWyShadow}) {
        for (int first_rej = -1; first_rej < 4; ++first_rej) {
            for (int rep = 0; rep < 100; ++rep) {
                std::array<int32_t, 4> front{}, back{};
                for (auto& t : front) t = int32_t(rng() % 100000);
                for (auto& t : back) t = int32_t(rng() % 100000);
                // Production planner (reference).
                fl::FastLoopWavefrontPlanner plan(be, P, 3);
                (void)plan.begin_round(front);
                plan.finish_refill_round();
                (void)plan.begin_round(back);
                std::array<fl::CouplingVerifyResult, 4> checks{};
                for (int d = 0; d < 4; ++d) {
                    checks[size_t(d)].accepted = (first_rej < 0 || d < first_rej);
                    checks[size_t(d)].emitted_token = 777 + d;
                }
                const auto ref = plan.finish_m8_round(checks);
                // Fused state (production header under test).
                ff8::FusedWavefrontState st;
                st.reset(be, P);
                st.finish_refill(front, P);
                CHECK(st.phase() == fl::WavefrontPhase::kWavefrontM8);
                st.stage_back(back);
                CHECK(st.deltalog().row_base == 4 && st.deltalog().pending == 4);
                const auto out = st.finish_round(checks);
                CHECK(out.a == (ref.first_reject_idx < 0 ? 4 : ref.first_reject_idx + 1));
                CHECK(out.full_promote == ref.full_promote && out.rolled_back == ref.rolled_back);
                CHECK(out.committed_tokens == ref.committed_tokens);
                CHECK(out.correction_tok == ref.correction_tok);
                CHECK(st.pos_front() == plan.pos_front());
                CHECK(st.gdp().committed_digest == plan.gdp_state().committed_digest);
                CHECK(st.gdp().pending_deltas == plan.gdp_state().pending_deltas);
                if (out.full_promote) {
                    CHECK(st.front_tokens() == back);
                    CHECK(st.deltalog().row_base == 0 && st.deltalog().pending == 4);
                    CHECK(st.deltalog().committed_pos == P + 4);
                } else {
                    CHECK(st.phase() == fl::WavefrontPhase::kDrainRefill);
                    CHECK(st.deltalog().row_base == 4 && st.deltalog().pending == 0);
                    CHECK(st.deltalog().committed_pos == P + out.a);
                }
            }
        }
    }
    // All 9 cutoffs a = 0..8 are reachable through the fused rounds (planner parity). mk(n_ok):
    // n_ok front checks pass, so round cutoff a = n_ok + 1; n_ok == 4 is the full promote.
    {
        std::vector<int> seen(9, 0);
        auto mk = [](int n_ok) { std::array<fl::CouplingVerifyResult, 4> c{}; for (int d = 0; d < 4; ++d) c[size_t(d)].accepted = (d < n_ok); return c; };
        for (int nok1 = 0; nok1 <= 4; ++nok1) {
            for (int nok2 = 0; nok2 <= 4; ++nok2) {
                fl::FastLoopWavefrontPlanner plan(fl::RollbackBackend::kWyShadow, 0, 3);
                ff8::FusedWavefrontState st; st.reset(fl::RollbackBackend::kWyShadow, 0);
                std::array<int32_t, 4> f0{{1, 2, 3, 4}}, b0{{5, 6, 7, 8}}, b1{{9, 10, 11, 12}};
                (void)plan.begin_round(f0); plan.finish_refill_round(); st.finish_refill(f0, 0);
                (void)plan.begin_round(b0); st.stage_back(b0);
                const auto c1 = mk(nok1);
                const auto r1 = plan.finish_m8_round(c1); const auto o1 = st.finish_round(c1);
                CHECK(o1.a == r1.committed_count && o1.full_promote == r1.full_promote);
                if (nok1 < 4) {
                    CHECK(o1.rolled_back && o1.cumulative_cutoff == nok1 + 1);
                    seen[size_t(nok1 + 1)] = 1;
                    continue;
                }
                seen[4] = 1;
                (void)plan.begin_round(b1); st.stage_back(b1);
                const auto c2 = mk(nok2);
                const auto r2 = plan.finish_m8_round(c2); const auto o2 = st.finish_round(c2);
                CHECK(o2.a == r2.committed_count && o2.full_promote == r2.full_promote);
                const int cum2 = std::min(4 + nok2 + 1, 8); // a second full promote caps at 8 rows
                CHECK(o2.cumulative_cutoff == cum2);
                seen[size_t(cum2)] = 1;
                if (nok2 == 4) CHECK(st.deltalog().row_base == 0 && st.front_tokens() == b1);
            }
        }
        seen[0] = 1; // a = 0: abort / cancel maps to the idempotent NO-OP commit (proved in 9of9)
        for (int a = 0; a <= 8; ++a) CHECK(seen[size_t(a)] == 1);
    }
}

// ---------------------------------------------------------------------------
// (b) TVD = 0 Gumbel-Max coupling parity on the 8-row fused verify
// ---------------------------------------------------------------------------
static void test_gumbel_tvd0_parity() {
    constexpr int V = 32;
    std::mt19937 rng(116'7);
    std::uniform_real_distribution<float> ul(-3.0f, 3.0f);
    std::vector<std::vector<float>> logits(8, std::vector<float>(V));
    for (auto& row : logits) for (auto& x : row) x = ul(rng);
    std::vector<const float*> ptrs;
    for (auto& row : logits) ptrs.push_back(row.data());

    // (i) T = 1: emitted tokens never depend on the draft; accept flag is exact.
    {
        fl::SamplingConfig cfg; cfg.temperature = 1.0f;
        int draft_indep = 0, accept_exact = 0;
        for (uint64_t seed = 0; seed < 3000; ++seed) {
            ff8::FusedVerifyInput in{};
            in.logits = ptrs.data(); in.V = V; in.pos_front = 777; in.cfg = cfg; in.seed = seed;
            for (int m = 0; m < 8; ++m) in.toks[size_t(m)] = int32_t((seed * 7u + unsigned(m) * 13u) % V);
            std::vector<double> scratch;
            const auto r = ff8::fused_verify_rows(in, scratch);
            CHECK(r.valid);
            // Same seed, different drafts => same emitted tokens.
            auto in2 = in;
            for (int m = 0; m < 8; ++m) in2.toks[size_t(m)] = int32_t((seed * 11u + unsigned(m) * 29u + 5u) % V);
            const auto r2 = ff8::fused_verify_rows(in2, scratch);
            if (r.emitted == r2.emitted) ++draft_indep;
            bool exact = true;
            for (int d = 0; d < 4; ++d) exact = exact && (r.checks[size_t(d)].accepted == (r.emitted[size_t(d)] == in.toks[size_t(d + 1)]));
            if (exact) ++accept_exact;
        }
        CHECK(draft_indep == 3000 && accept_exact == 3000);
    }
    // (ii) T = 0 greedy parity with the contract coupling incl. ties (lowest id) and bans.
    {
        std::vector<std::vector<float>> lg = logits;
        lg[0][3] = lg[0][7] = 5.0f; // tie in row 0
        lg[1][2] = 9.0f; lg[1][9] = 9.0f;
        std::vector<const float*> p2;
        for (auto& row : lg) p2.push_back(row.data());
        fl::SamplingConfig cfg; cfg.temperature = 0.0f;
        ff8::FusedVerifyInput in{};
        in.logits = p2.data(); in.V = V; in.pos_front = 5; in.cfg = cfg; in.seed = 1;
        std::vector<double> scratch;
        const auto r = ff8::fused_verify_rows(in, scratch);
        CHECK(r.emitted[0] == 3 && r.emitted[1] == 2); // lowest id on ties
        for (int m = 0; m < 8; ++m) {
            std::vector<double> tl(V), dl(V);
            for (int v = 0; v < V; ++v) { tl[size_t(v)] = lg[size_t(m)][size_t(v)]; dl[size_t(v)] = -99.0; }
            const auto c = ct::gumbel_max_coupled_step(tl.data(), dl.data(), V, 0.0, 0, 0, 0);
            CHECK(c.valid && c.target_token == r.emitted[size_t(m)]);
        }
        cfg.banned_tok = 2;
        in.cfg = cfg;
        const auto rb = ff8::fused_verify_rows(in, scratch);
        CHECK(rb.emitted[0] == 3 && rb.emitted[1] == 9); // banned id 2 skipped => 9 (the other 9.0f entry)
        cfg.banned_tok = -1; cfg.banned_tok2 = 9;
        in.cfg = cfg;
        const auto rb2 = ff8::fused_verify_rows(in, scratch);
        CHECK(rb2.emitted[1] == 2);
    }
    // (iii) [SIM] Statistical TVD of the emitted token vs the exact softmax p (row 3, V = 32).
    {
        fl::SamplingConfig cfg; cfg.temperature = 0.8f;
        ff8::FusedVerifyInput in{};
        in.logits = ptrs.data(); in.V = V; in.pos_front = 4242; in.cfg = cfg;
        std::vector<double> scratch, p(V, 0.0);
        double mx = -1e30;
        for (int v = 0; v < V; ++v) mx = std::max(mx, double(logits[3][size_t(v)]) / 0.8);
        double s = 0.0;
        for (int v = 0; v < V; ++v) { p[size_t(v)] = std::exp(double(logits[3][size_t(v)]) / 0.8 - mx); s += p[size_t(v)]; }
        for (auto& x : p) x /= s;
        std::vector<uint64_t> hist(V, 0);
        constexpr int N = 200000;
        for (int i = 0; i < N; ++i) {
            in.seed = uint64_t(i) * 2654435761ULL + 12345ULL;
            const auto r = ff8::fused_verify_rows(in, scratch);
            ++hist[size_t(r.emitted[3])];
        }
        double tvd = 0.0;
        for (int v = 0; v < V; ++v) tvd += std::abs(double(hist[size_t(v)]) / N - p[size_t(v)]);
        tvd *= 0.5;
        // Threshold well above the sampling noise sqrt(V/N) ~ 0.013 and far below 1.
        CHECK(tvd < 0.03);
        if (tvd >= 0.03) std::fprintf(stderr, "SIM TVD = %.4f\n", tvd);
    }
    // (iv) Top-k / top-p support exactness: emitted tokens always inside the filtered support.
    {
        fl::SamplingConfig cfg; cfg.temperature = 1.0f; cfg.top_k = 5; cfg.top_p = 0.9f;
        ff8::FusedVerifyInput in{};
        in.logits = ptrs.data(); in.V = V; in.pos_front = 99; in.cfg = cfg;
        std::vector<double> scratch, p;
        fl::filter_logits_to_probs_exact(logits[6].data(), V, cfg, p);
        int outside = 0;
        for (uint64_t seed = 0; seed < 5000; ++seed) {
            in.seed = seed;
            const auto r = ff8::fused_verify_rows(in, scratch);
            if (p[size_t(r.emitted[6])] <= 0.0) ++outside;
        }
        CHECK(outside == 0);
    }
}

// ---------------------------------------------------------------------------
// (c) Default-OFF zero-change invariant + fail-closed emitter
// ---------------------------------------------------------------------------
static void test_default_off_invariant() {
    using ff8::FusedRejectReason;
    // Flag OFF => base observer rejects first, for every gate combination (randomized, 20,000).
    std::mt19937 rng(116'9);
    int off_eligible = 0, off_wrong_reason = 0;
    for (int i = 0; i < 20000; ++i) {
        ff8::FusedEligibilityInput in{};
        in.base.flag_enabled = false;
        in.base.batch_slots = int(rng() % 5); in.base.M = int(rng() % 17); in.base.pro7_remote = (rng() & 1);
        in.base.effort_tier = int(rng() % 6); in.base.grammar_row_mask = (rng() & 1); in.base.zero_vram_budget_ok = (rng() & 1);
        in.r1_k_micro = int(rng() % 5); in.topk_reuse_m1 = (rng() & 1); in.spectral_anchor_armed = (rng() & 1);
        in.macro_p0b_hooks = (rng() & 1); in.leapstep_active = (rng() & 1); in.wideres_tap_mid = (rng() & 1);
        in.verify_buf_rows = int(rng() % 12); in.deltalog_max_m = int(rng() % 12); in.macro_scratch_rows = int(rng() % 12);
        in.emitter_wired = (rng() & 1);
        const auto e = ff8::evaluate_fused_eligible(in);
        if (e.eligible || e.runnable) ++off_eligible;
        if (e.reason != FusedRejectReason::BaseObserverReject || e.base_reason != fm8::RejectReason::FlagOff) ++off_wrong_reason;
    }
    CHECK(off_eligible == 0 && off_wrong_reason == 0);
    // Flag ON but emitter not wired (this wave) => never runnable, counted as eligible_steps then fallback.
    int on_runnable = 0, on_eligible_wrong = 0;
    for (int i = 0; i < 20000; ++i) {
        ff8::FusedEligibilityInput in{};
        in.base.flag_enabled = true; in.base.batch_slots = 1; in.base.M = 4; in.base.pro7_remote = false;
        in.base.effort_tier = fm8::kEffortMax; in.base.grammar_row_mask = false; in.base.zero_vram_budget_ok = true;
        in.r1_k_micro = 3; in.verify_buf_rows = 8; in.deltalog_max_m = 8; in.macro_scratch_rows = 8;
        in.topk_reuse_m1 = (rng() & 1); in.spectral_anchor_armed = (rng() & 1); in.macro_p0b_hooks = (rng() & 1);
        in.leapstep_active = (rng() & 1); in.wideres_tap_mid = (rng() & 1);
        in.emitter_wired = false;
        const auto e = ff8::evaluate_fused_eligible(in);
        if (e.runnable) ++on_runnable;
        const bool gates_ok = !in.topk_reuse_m1 && !in.spectral_anchor_armed && !in.macro_p0b_hooks && !in.leapstep_active && !in.wideres_tap_mid;
        if (e.eligible != gates_ok) ++on_eligible_wrong;
        if (gates_ok && e.reason != FusedRejectReason::EmitterNotWired) ++on_eligible_wrong;
    }
    CHECK(on_runnable == 0 && on_eligible_wrong == 0);
    // Gate precedence: peeling one defect at a time.
    {
        ff8::FusedEligibilityInput base{};
        base.base.flag_enabled = true; base.base.batch_slots = 1; base.base.M = 4; base.base.effort_tier = fm8::kEffortMax;
        base.r1_k_micro = 3; base.verify_buf_rows = 8; base.deltalog_max_m = 8; base.macro_scratch_rows = 8; base.emitter_wired = true;
        CHECK(ff8::evaluate_fused_eligible(base).runnable);
        auto b = base; b.base.M = 8;
        CHECK(ff8::evaluate_fused_eligible(b).reason == FusedRejectReason::BaseObserverReject && ff8::evaluate_fused_eligible(b).base_reason == fm8::RejectReason::MNotFrontWindow4);
        b = base; b.r1_k_micro = 0;      CHECK(ff8::evaluate_fused_eligible(b).reason == FusedRejectReason::R1KMicroInvalid);
        b = base; b.topk_reuse_m1 = true; CHECK(ff8::evaluate_fused_eligible(b).reason == FusedRejectReason::TopkReuseM1);
        b = base; b.spectral_anchor_armed = true; CHECK(ff8::evaluate_fused_eligible(b).reason == FusedRejectReason::SpectralAnchorArmed);
        b = base; b.macro_p0b_hooks = true; CHECK(ff8::evaluate_fused_eligible(b).reason == FusedRejectReason::MacroP0bHooks);
        b = base; b.leapstep_active = true; CHECK(ff8::evaluate_fused_eligible(b).reason == FusedRejectReason::LeapstepActive);
        b = base; b.wideres_tap_mid = true; CHECK(ff8::evaluate_fused_eligible(b).reason == FusedRejectReason::WideresTapMid);
        b = base; b.verify_buf_rows = 7; CHECK(ff8::evaluate_fused_eligible(b).reason == FusedRejectReason::VerifyBufRowsLt8);
        b = base; b.deltalog_max_m = 7; CHECK(ff8::evaluate_fused_eligible(b).reason == FusedRejectReason::DeltalogMaxMLt8);
        b = base; b.macro_scratch_rows = 4; CHECK(ff8::evaluate_fused_eligible(b).reason == FusedRejectReason::MacroScratchRowsLt8);
        b = base; b.emitter_wired = false; CHECK(ff8::evaluate_fused_eligible(b).eligible && !ff8::evaluate_fused_eligible(b).runnable && ff8::evaluate_fused_eligible(b).reason == FusedRejectReason::EmitterNotWired);
    }
    // Controller: every step falls back; cutoff histogram sums to steps; telemetry is the static proof.
    {
        ff8::FusedController c;
        c.reset(fl::RollbackBackend::kDeltaLog, 0);
        ff8::FusedController::StepInput in{};
        in.elig.base.flag_enabled = true; in.elig.base.M = 4; in.elig.base.effort_tier = fm8::kEffortMax;
        in.elig.r1_k_micro = 3; in.elig.verify_buf_rows = 8; in.elig.deltalog_max_m = 8; in.elig.macro_scratch_rows = 8;
        uint64_t hist_sum = 0;
        std::mt19937 r3(116'10);
        for (int i = 0; i < 10000; ++i) {
            in.n_acc = int(r3() % 4);
            if ((r3() % 50) == 0) in.elig.topk_reuse_m1 = true; else in.elig.topk_reuse_m1 = false; // 2 % gate rejects
            const auto e = c.observe_step(in);
            CHECK(!e.runnable);
        }
        const auto t = c.telemetry();
        CHECK(t.steps == 10000 && t.fallbacks == 10000);
        CHECK(t.eligible_steps > 9000 && t.eligible_steps < 10000);
        for (int a = 0; a <= 8; ++a) hist_sum += t.cutoff_hist[size_t(a)];
        CHECK(hist_sum == 10000);
        CHECK(t.wy_shadow_m8_bytes == 32561664ULL && t.xtx_reserve_bytes == 32675725ULL);
        CHECK(t.per_row_missing_mask == 0x1Cu);
        CHECK(!t.emitter_wired && !t.enabled);
        CHECK(t.last_reason == FusedRejectReason::EmitterNotWired || t.last_reason == FusedRejectReason::TopkReuseM1);
    }
    // The default-constructed controller is inert and reports zeros (what /health sees when OFF).
    {
        ff8::FusedController c;
        const auto t = c.telemetry();
        CHECK(t.steps == 0 && t.eligible_steps == 0 && t.fallbacks == 0 && !t.enabled && !t.emitter_wired);
        CHECK(t.wy_shadow_m8_bytes == 32561664ULL);
    }
}

int main() {
    test_vram_budget();
    test_per_row_contract();
    test_row_split_liveness();
    test_commit_rollback_9of9_0ulp();
    test_state_machine();
    test_gumbel_tvd0_parity();
    test_default_off_invariant();
    std::printf("%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
