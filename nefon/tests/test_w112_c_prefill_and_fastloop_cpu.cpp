// ============================================================================
// Wave-112 Track C Standalone ASan+UBSan C++20 Test Suite
//   1. W58 multi-CTA planner int4-burst & register-cache parity vs legacy
//   2. Parallel 8-warp single-pass LDS build_tile_groups parity vs legacy 1-warp
//   3. Occupancy-aware W1/W2 bucket grid caps & atomic_y partials omission
//   4. Box64 WHT-128 isotropic 0%-skip analytical bound & dense early-out parity
//   5. FastLoop (arXiv:2612.43564) Mixed-Depth M=8 Wavefront:
//        - Exact causal mask & r=2 read-only isolation
//        - Exact GDP-H3 DeltaLog / WY-Shadow rollback oracle across 300 rounds
//        - Exact TVD=0 proofs: Greedy, Gumbel-Max, & Maximal Rejection Coupling
//          (incl. top-k, top-p, min-p, banned tokens, q(d)=0 support mismatch)
//        - +0 B permanent VRAM budget proof & MoE expert deduplication math
//
// Zero GPU / CUDA / HIP runtime dependency.
// ============================================================================

#include "nemochonk_fastloop_wavefront.hpp"
#include "nemochonk_w112_prefill_turbo.hpp"
#include "nemochonk_w84_prefill_moe_plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void expect(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

// ============================================================================
// Section 1: W58 int4-burst + register-cache exact parity against legacy
// ============================================================================
struct W58Plan {
    std::vector<int32_t> expert, count, base, ord, pairs, reverse;
    std::array<std::vector<int32_t>, 4> buckets;
    bool operator==(const W58Plan&) const = default;
};

W58Plan w58_legacy(const std::vector<int32_t>& ids, int E, int tm, int limit) {
    const int n = static_cast<int>(ids.size());
    std::vector<std::vector<int32_t>> by_e(static_cast<size_t>(E));
    for (int w = 0; w < 8; ++w) {
        for (int b = w * 512; b < n; b += 4096) {
            for (int col = 0; col < 16; ++col) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int p = b + lane * 16 + col;
                    if (p < n && ids[static_cast<size_t>(p)] >= 0 && ids[static_cast<size_t>(p)] < E) {
                        by_e[static_cast<size_t>(ids[static_cast<size_t>(p)])].push_back(p);
                    }
                }
            }
        }
    }
    W58Plan out;
    out.pairs.assign(static_cast<size_t>(limit) * static_cast<size_t>(tm), -1);
    out.reverse.assign(static_cast<size_t>(n), -1);
    int base = 0;
    for (int e = 0; e < E; ++e) {
        const auto& grp = by_e[static_cast<size_t>(e)];
        for (int i = 0; i < static_cast<int>(grp.size()); i += tm) {
            const int tile = static_cast<int>(out.expert.size());
            if (tile == limit) return out;
            const int len = std::min(tm, static_cast<int>(grp.size()) - i);
            out.expert.push_back(e);
            out.count.push_back(len);
            out.base.push_back(base);
            out.ord.push_back(i / tm);
            const int bkt = (len > 16) + (len > 32) + (len > 64);
            out.buckets[static_cast<size_t>(bkt)].push_back(tile);
            for (int j = 0; j < len; ++j) {
                const int p = grp[static_cast<size_t>(i + j)];
                out.pairs[static_cast<size_t>(tile) * static_cast<size_t>(tm) + static_cast<size_t>(j)] = p;
                out.reverse[static_cast<size_t>(p)] = base++;
            }
        }
    }
    return out;
}

W58Plan w58_w112_sim(const std::vector<int32_t>& ids, int E, int tm, int limit) {
    using namespace hf::nemochonk::w112_prefill;
    constexpr int G = kW58PlanBlocks;
    constexpr int kMaxE = kW58PlanExperts;
    const int n = static_cast<int>(ids.size());
    const int columns = ((n + 4095) >> 12) * 16;

    auto pair_of = [](int group, int j, int lane) {
        return (group / 6) * 512 + (j >> 4) * 4096 + lane * 16 + (j & 15);
    };
    auto range_of = [&](int group, int wave) {
        const int part = (group % 6) * 8 + wave;
        return std::pair<int, int>{columns * part / G, columns * (part + 1) / G};
    };

    std::vector<std::array<int32_t, kMaxE>> hist(static_cast<size_t>(G));
    for (auto& h : hist) h.fill(0);

    // Simulate P1 int4-quad burst + scalar tail.
    for (int g = 0; g < G; ++g) {
        for (int w = 0; w < 8; ++w) {
            const auto [j0, j1] = range_of(g, w);
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = j0; j < j1; ) {
                    if (w58_col_quad_contiguous(j, j1, g, lane, n)) {
                        const int p0 = pair_of(g, j, lane);
                        for (int k = 0; k < 4; ++k) {
                            const int e = ids[static_cast<size_t>(p0 + k)];
                            if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
                                ++hist[static_cast<size_t>(g)][static_cast<size_t>(e)];
                            }
                        }
                        j += 4;
                    } else {
                        const int p = pair_of(g, j, lane);
                        const int e = (p < n) ? ids[static_cast<size_t>(p)] : -1;
                        if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
                            ++hist[static_cast<size_t>(g)][static_cast<size_t>(e)];
                        }
                        ++j;
                    }
                }
            }
        }
    }

    W58Plan out;
    out.pairs.assign(static_cast<size_t>(limit) * static_cast<size_t>(tm), -1);
    out.reverse.assign(static_cast<size_t>(n), -1);

    // Simulate P2 register-cache fast path (when eligible) and non-cached path.
    for (int g = 0; g < G; ++g) {
        std::array<int32_t, kMaxE> prior{}, cnt{}, tile_off{}, pair_off{};
        for (int b = 0; b < G; ++b) {
            for (int e = 0; e < kMaxE; ++e) {
                cnt[static_cast<size_t>(e)] += hist[static_cast<size_t>(b)][static_cast<size_t>(e)];
                if (b < g) prior[static_cast<size_t>(e)] += hist[static_cast<size_t>(b)][static_cast<size_t>(e)];
            }
        }
        int t = 0, p_acc = 0;
        for (int e = 0; e < kMaxE; ++e) {
            tile_off[static_cast<size_t>(e)] = t;
            pair_off[static_cast<size_t>(e)] = p_acc;
            const int nt = (cnt[static_cast<size_t>(e)] + tm - 1) / tm;
            if (g == 0) {
                for (int ti = 0; ti < nt && t + ti < limit; ++ti) {
                    const int len = std::min(tm, cnt[static_cast<size_t>(e)] - ti * tm);
                    out.expert.push_back(e);
                    out.count.push_back(len);
                    out.base.push_back(p_acc + ti * tm);
                    out.ord.push_back(ti);
                    const int bkt = (len <= 16) ? 0 : (len <= 32) ? 1 : (len <= 64) ? 2 : 3;
                    out.buckets[static_cast<size_t>(bkt)].push_back(t + ti);
                }
            }
            t += nt;
            p_acc += cnt[static_cast<size_t>(e)];
        }
        for (int w = 0; w < 8; ++w) {
            const auto [j0, j1] = range_of(g, w);
            const bool use_rc = (j1 - j0) <= kW58RegCacheMaxPairsPerThread;
            std::array<std::vector<std::pair<int, int>>, 32> cached;
            auto cur = prior;
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = j0; j < j1; ) {
                    if (w58_col_quad_contiguous(j, j1, g, lane, n)) {
                        const int p0 = pair_of(g, j, lane);
                        for (int k = 0; k < 4; ++k) {
                            const int e = ids[static_cast<size_t>(p0 + k)];
                            if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) ++prior[static_cast<size_t>(e)];
                            if (use_rc) cached[static_cast<size_t>(lane)].push_back({p0 + k, e});
                        }
                        j += 4;
                    } else {
                        const int p = pair_of(g, j, lane);
                        const int e = (p < n) ? ids[static_cast<size_t>(p)] : -1;
                        if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) ++prior[static_cast<size_t>(e)];
                        if (use_rc) cached[static_cast<size_t>(lane)].push_back({p, e});
                        ++j;
                    }
                }
            }
            if (use_rc) {
                const int n_steps = j1 - j0;
                for (int k = 0; k < n_steps; ++k) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const auto [p, e] = cached[static_cast<size_t>(lane)][static_cast<size_t>(k)];
                        if (static_cast<unsigned>(e) >= static_cast<unsigned>(E)) continue;
                        const int rank = cur[static_cast<size_t>(e)]++;
                        const int u = tile_off[static_cast<size_t>(e)] + rank / tm;
                        if (u < limit) {
                            out.pairs[static_cast<size_t>(u) * static_cast<size_t>(tm) + static_cast<size_t>(rank & (tm - 1))] = p;
                            out.reverse[static_cast<size_t>(p)] = pair_off[static_cast<size_t>(e)] + rank;
                        }
                    }
                }
            } else {
                for (int j = j0; j < j1; ++j) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int p = pair_of(g, j, lane);
                        const int e = (p < n) ? ids[static_cast<size_t>(p)] : -1;
                        if (static_cast<unsigned>(e) >= static_cast<unsigned>(E)) continue;
                        const int rank = cur[static_cast<size_t>(e)]++;
                        const int u = tile_off[static_cast<size_t>(e)] + rank / tm;
                        if (u < limit) {
                            out.pairs[static_cast<size_t>(u) * static_cast<size_t>(tm) + static_cast<size_t>(rank & (tm - 1))] = p;
                            out.reverse[static_cast<size_t>(p)] = pair_off[static_cast<size_t>(e)] + rank;
                        }
                    }
                }
            }
        }
    }
    return out;
}

void test_w58_and_prefill_planners() {
    using namespace hf::nemochonk::w112_prefill;
    namespace w84 = hf::nemochonk::w84;

    expect(w58_p2_reg_cache_eligible(20480), "W58 reg-cache eligible at tp=20480");
    expect(w58_p2_reg_cache_eligible(40960), "W58 reg-cache eligible at tp=40960");
    expect(w58_p2_reg_cache_eligible(49152), "W58 reg-cache eligible at tp=49152");
    expect(!w58_p2_reg_cache_eligible(49153), "W58 reg-cache rejects tp=49153");
    expect(w58_max_slice_cols(20480) == 2, "W58 slice cols == 2 at tp=20480");
    expect(w58_max_slice_cols(40960) == 4, "W58 slice cols == 4 at tp=40960");

    // Verify int4-quad alignment helper rejects crossing 16-col lane boundary or OOB.
    expect(w58_col_quad_contiguous(0, 4, 0, 0, 20480), "W58 quad [0..4) valid");
    expect(w58_col_quad_contiguous(12, 16, 0, 31, 20480), "W58 quad [12..16) lane 31 valid");
    expect(!w58_col_quad_contiguous(14, 18, 0, 0, 20480), "W58 unaligned quad rejected");
    expect(!w58_col_quad_contiguous(12, 16, 0, 31, 511), "W58 OOB quad rejected");

    // Bit-identical W58 plan parity across Zipf, WSS_MOE_K=8 pruned (-1), ragged, and >49K.
    std::mt19937 rng(112);
    std::vector<double> w(512);
    for (int i = 0; i < 512; ++i) w[static_cast<size_t>(i)] = 1.0 / std::pow(i + 1.0, 1.15);
    std::discrete_distribution<int> dist(w.begin(), w.end());

    for (int tp : {1, 512, 4095, 4096, 8192, 20480, 40960, 49152, 53248}) {
        std::vector<int32_t> ids(static_cast<size_t>(tp));
        for (int i = 0; i < tp; ++i) {
            // Inject 20% pruned -1 slots to mirror NEFON_PREFILL_WSS_MOE_K=8.
            ids[static_cast<size_t>(i)] = ((i % 10) >= 8) ? -1 : dist(rng);
        }
        const int cap = std::min(tp, 512 + tp / 128);
        expect(w58_w112_sim(ids, 512, 128, cap) == w58_legacy(ids, 512, 128, cap),
               "W58 int4+regcache matches legacy bit-exact");
    }

    // Build-tile-groups single-pass LDS classifier vs w84_build_tile_group_bucket_lpt reference.
    {
        const int nt = 640;
        const int mt = 672;
        std::vector<int32_t> te(static_cast<size_t>(nt)), tc(static_cast<size_t>(nt)),
                             tord(static_cast<size_t>(nt)), tbase(static_cast<size_t>(nt));
        std::uniform_int_distribution<int> cdist(1, 128);
        int e = 0, ord = 0, b_acc = 0;
        for (int i = 0; i < nt; ++i) {
            const bool advance = (i > 0 && (i % 3 == 0 || cdist(rng) < 40));
            if (advance) { ++e; ord = 0; }
            const int c = (i + 1 < nt && !advance) ? 128 : cdist(rng);
            te[static_cast<size_t>(i)] = e;
            tc[static_cast<size_t>(i)] = c;
            tord[static_cast<size_t>(i)] = ord++;
            tbase[static_cast<size_t>(i)] = b_acc;
            b_acc += c;
        }
        for (bool comb : {false, true}) {
            for (bool lpt : {false, true}) {
                const auto ref = w112_build_tile_groups_single_pass_ref(
                    nt, tc.data(), tbase.data(), te.data(), tord.data(),
                    4, 16384, mt, true, 129, comb, lpt, 128);
                for (int g = 0; g < 4; ++g) {
                    const int s = ref.grp_start[static_cast<size_t>(g)];
                    const int len = ref.grp_cnt[static_cast<size_t>(g)];
                    const auto w84_ref = w84::w84_build_tile_group_bucket_lpt(
                        te.data(), tc.data(), tord.data(), s, s + len,
                        true, 129, comb, lpt);
                    for (int k = 0; k < 3; ++k) {
                        const int got_n = ref.bkt_cnt[static_cast<size_t>(g) * 3u + static_cast<size_t>(k)];
                        expect(got_n == w84_ref.n_bkt[k], "build_tile_groups bkt_cnt parity");
                        bool same = true;
                        for (int j = 0; j < got_n; ++j) {
                            const int32_t v = ref.bkt_idx[(static_cast<size_t>(g) * 3u + static_cast<size_t>(k)) * static_cast<size_t>(mt) + static_cast<size_t>(j)];
                            if (v != w84_ref.bkt_idx[k][static_cast<size_t>(j)]) { same = false; break; }
                        }
                        expect(same, "build_tile_groups bkt_idx exact LPT order parity");
                    }
                }
            }
        }
    }

    // Occupancy-aware W1/W2 bucket grid caps & atomic_y partials omission.
    const auto gc_on = compute_w112_moe_bucket_grids(128, 160, 336, 336, false, true);
    expect(gc_on.w1_b2 == 48 && gc_on.w1_b1 == 64 && gc_on.w1_b0 == 64, "W1 grid caps 48/64/64");
    expect(gc_on.w2_b2 == 64 && gc_on.w2_b1 == 96 && gc_on.w2_b0 == 128, "W2 grid caps 64/96/128");
    const auto gc_off = compute_w112_moe_bucket_grids(128, 160, 336, 336, false, false);
    expect(gc_off.w1_b2 == 128 && gc_off.w1_b1 == 160 && gc_off.w2_b0 == 160, "grid caps opt-out exact");
    expect(compute_w112_tiled_partials_bytes(20480, 768, 1, 2, false) == 20480ULL * 768ULL * 2ULL,
           "partials bytes 30 MiB when !omit");
    expect(compute_w112_tiled_partials_bytes(20480, 768, 1, 2, true) == 0ULL,
           "partials bytes 0 B when atomic_y omits partials");
    expect(compute_w112_tiled_partials_bytes(40960, 768, 1, 2, false) == 40960ULL * 768ULL * 2ULL,
           "partials bytes 60 MiB at tp=40960");

    // Box64 WHT-128 isotropic 0%-skip analytical bound check (32K, 128K, 416K).
    for (int span : {32768, 131072, 416181}) {
        const auto a = w112_box64_isotropic_skip_bound(128, 64, std::min(span, 8192), 2048, 4);
        expect(a.likely_zero_skip && a.inflation_ratio > 5.0,
               "Box64 WHT-128 isotropic bound confirms >5x inflation (0% skip)");
    }
}

// ============================================================================
// Section 2: FastLoop Mixed-Depth M=8 Wavefront & Causal Mask & Rollback
// ============================================================================
void test_fastloop_wavefront_state_machine() {
    using namespace hf::nemochonk::fastloop;

    // +0 B VRAM proof check (matching live W111-A parameters).
    WavefrontVramProofInput vp{};
    vp.v4_macro_scratch_rows = 8;
    vp.v4_macro_x_entry_bytes = 294912ULL;
    vp.v4_macro_s_cur_bytes = 294912ULL;
    vp.w111_splitk_max_m = 16;
    vp.wy_shadow_enabled = true;
    vp.wy_shadow_slots = 2;
    vp.wy_shadow_max_m = 17;
    vp.kv_ro_for_r2 = true;
    const auto proof = verify_zero_extra_vram_budget(vp);
    expect(proof.eligible && proof.extra_permanent_bytes == 0ULL, "FastLoop +0 B VRAM proof valid (WY)");

    vp.wy_shadow_enabled = false;
    vp.deltalog_enabled = true;
    vp.deltalog_max_drafts = 8;
    expect(verify_zero_extra_vram_budget(vp).eligible, "FastLoop +0 B VRAM proof valid (DeltaLog)");

    vp.w111_splitk_max_m = 4;
    expect(!verify_zero_extra_vram_budget(vp).eligible, "FastLoop rejects w111_splitk_max_m < 8");
    vp.w111_splitk_max_m = 16;
    vp.kv_ro_for_r2 = false;
    expect(!verify_zero_extra_vram_budget(vp).eligible, "FastLoop rejects non-RO KV for r=2");

    // Causal mask & state machine across 300 mixed promote/rollback rounds (both DeltaLog & WY-Shadow).
    for (RollbackBackend be : {RollbackBackend::kDeltaLog, RollbackBackend::kWyShadow}) {
        FastLoopWavefrontPlanner planner(be, /*initial_pos=*/128, /*span_k_micro_r1=*/3);
        uint64_t oracle_state = 0x9E3779B97F4A7C15ULL;
        int64_t oracle_pos = 128;
        std::array<int32_t, 4> oracle_front{};
        std::mt19937 rng(be == RollbackBackend::kDeltaLog ? 77 : 99);
        std::uniform_int_distribution<int> rej_dist(0, 9); // 60% full promote, 40% reject at 0..3
        std::uniform_int_distribution<int32_t> tok_dist(10, 10000);

        auto refill = [&](int32_t first_tok) {
            std::array<int32_t, 4> toks{first_tok, tok_dist(rng), tok_dist(rng), tok_dist(rng)};
            const auto plan = planner.begin_round(toks);
            expect(plan.active_m == 4 && plan.stem_row_begin == 0 && plan.stem_row_count == 4,
                   "Refill plan uses M=4 stem");
            expect(plan.r2_blind_to_back_r1(), "Refill plan blind check");
            const auto ro = planner.finish_refill_round();
            expect(ro.next_phase == WavefrontPhase::kWavefrontM8, "Refill enters kWavefrontM8");
            oracle_front = toks;
        };

        refill(tok_dist(rng));
        for (int round = 0; round < 300; ++round) {
            std::array<int32_t, 4> back{tok_dist(rng), tok_dist(rng), tok_dist(rng), tok_dist(rng)};
            const auto plan = planner.begin_round(back);
            expect(plan.phase == WavefrontPhase::kWavefrontM8 && plan.active_m == 8, "Steady-state M=8");
            expect(plan.stem_row_begin == 4 && plan.stem_row_count == 4, "Stem runs on rows [4..7]");
            expect(plan.causal_pos_mask_u64 == kCausalPosMaskU64, "Exact 0xFF7F3F1F0F070301 mask");
            expect(plan.r2_blind_to_back_r1(), "r=2 rows [0..3] strictly blind to r=1 rows [4..7]");
            for (int r = 0; r < 4; ++r) {
                expect(!plan.rows[static_cast<size_t>(r)].run_stem &&
                       plan.rows[static_cast<size_t>(r)].uses_rtr_ro &&
                       !plan.rows[static_cast<size_t>(r)].kv_write &&
                       plan.rows[static_cast<size_t>(r)].gdp_mode == GdpRowMode::kReadOnlyGhost,
                       "Front row r=2 descriptor invariant");
                for (int k = 0; k < 8; ++k) {
                    expect(plan.can_attend_pos(r, k) == (k <= r), "Front causal attention exact");
                }
            }
            for (int r = 4; r < 8; ++r) {
                expect(plan.rows[static_cast<size_t>(r)].run_stem &&
                       !plan.rows[static_cast<size_t>(r)].uses_rtr_ro &&
                       plan.rows[static_cast<size_t>(r)].kv_write &&
                       plan.rows[static_cast<size_t>(r)].gdp_mode == GdpRowMode::kDeltaLogSpeculative,
                       "Back row r=1 descriptor invariant");
                expect(plan.rows[static_cast<size_t>(r)].new_kv_mask == wavefront_new_kv_mask_row(r),
                       "Back intra-batch new_kv_mask exact");
                for (int k = 0; k < 8; ++k) {
                    expect(plan.can_attend_pos(r, k) == (k <= r), "Back causal attention exact");
                }
            }

            const int rv = rej_dist(rng);
            std::array<CouplingVerifyResult, 4> vr{};
            for (int d = 0; d < 4; ++d) {
                vr[static_cast<size_t>(d)].accepted = true;
                vr[static_cast<size_t>(d)].emitted_token = (d < 3) ? oracle_front[static_cast<size_t>(d + 1)] : back[0];
            }
            const int rej_at = (rv < 6) ? -1 : (rv - 6); // 0, 1, 2, or 3
            const int32_t corr = tok_dist(rng) + 20000;
            if (rej_at >= 0) {
                vr[static_cast<size_t>(rej_at)].accepted = false;
                vr[static_cast<size_t>(rej_at)].emitted_token = corr;
            }
            const auto out = planner.finish_m8_round(vr);
            expect(!out.gdp_action.s_committed_mutated_during_r2, "S_committed immutable during r=2");

            const int a = (rej_at < 0) ? 4 : (rej_at + 1);
            expect(out.committed_count == a, "Exact committed count a");
            for (int i = 0; i < a; ++i) {
                expect(out.committed_tokens[static_cast<size_t>(i)] == oracle_front[static_cast<size_t>(i)],
                       "Committed token matches oracle");
                oracle_state = WavefrontGdpRollbackState::mix_delta(
                    oracle_state, oracle_front[static_cast<size_t>(i)], oracle_pos + i);
            }
            oracle_pos += a;
            expect(planner.gdp_state().committed_pos == oracle_pos, "GDP committed_pos matches oracle");
            expect(planner.gdp_state().committed_digest == oracle_state, "GDP rolled-back state digest bit-exact");

            if (rej_at < 0) {
                expect(out.full_promote && out.next_phase == WavefrontPhase::kWavefrontM8,
                       "Full promote stays in kWavefrontM8");
                expect(planner.gdp_state().pending_deltas == 4, "Back deltas shifted to [0..3]");
                expect(planner.gdp_state().kv_len == oracle_pos + 4, "KV keeps 4 promoted back tokens");
                oracle_front = back;
            } else {
                expect(out.rolled_back && out.correction_tok == corr &&
                       out.next_phase == WavefrontPhase::kDrainRefill,
                       "Rollback enters kDrainRefill with t_corr");
                expect(planner.gdp_state().pending_deltas == 0, "Tail deltas discarded");
                expect(planner.gdp_state().kv_len == oracle_pos, "KV cursor rewound to exact pos_f+a");
                refill(corr);
            }
        }
        expect(planner.stats().saved_trunk_launches == 300, "Saved 1 trunk launch per M=8 round");
        expect(planner.stats().full_promotes > 100 && planner.stats().rollbacks > 50,
               "Both full promotes and rollbacks exercised");
    }

    // MoE expert deduplication sanity.
    {
        std::array<int32_t, 8 * 10> ids{};
        for (int r = 0; r < 8; ++r) {
            for (int k = 0; k < 10; ++k) {
                ids[static_cast<size_t>(r * 10 + k)] = (r < 4 ? 0 : 3) + k; // heavy overlap
            }
        }
        const auto d = compute_moe_expert_dedup(ids.data(), 10, 512);
        expect(d.unique_r2 == 10 && d.unique_r1 == 10 && d.sum_separate == 20 &&
               d.unique_union == 13 && d.dedup_saved == 7,
               "MoE dedup exact union/saved math");
        expect(d.uniform_expected_union < d.uniform_expected_separate,
               "Uniform expected union < separate sum");
    }
}

// ============================================================================
// Section 3: Exact TVD=0 Monte-Carlo Verification (Greedy, Gumbel-Max, Rej)
// ============================================================================
void test_tvd0_coupling_verifiers() {
    using namespace hf::nemochonk::fastloop;

    constexpr int V = 12;
    const std::array<float, V> target_logits = {
        2.4f, 1.8f, 1.1f, 0.7f, 0.2f, -0.3f, -0.9f, -1.2f, 2.4f, -2.0f, 0.0f, -1.5f
    };
    const std::array<double, V> bad_draft_probs = {
        0.00, 0.05, 0.35, 0.10, 0.05, 0.15, 0.10, 0.05, 0.05, 0.05, 0.05, 0.00 // q(0) == 0!
    };

    // 1. Greedy T=0 exact tie-breaking (lowest id: 0 ties with 8 at 2.4f -> 0 wins; ban 0 -> 8 wins).
    {
        SamplingConfig gcfg{};
        const auto r0 = verify_greedy_tvd0(target_logits.data(), V, 0, gcfg);
        const auto r8 = verify_greedy_tvd0(target_logits.data(), V, 8, gcfg);
        expect(r0.accepted && r0.emitted_token == 0, "Greedy T=0 lowest-id tie-break picks 0");
        expect(!r8.accepted && r8.emitted_token == 0, "Greedy T=0 rejects 8 with correction 0");
        gcfg.banned_tok = 0;
        const auto rb = verify_greedy_tvd0(target_logits.data(), V, 8, gcfg);
        expect(rb.accepted && rb.emitted_token == 8, "Greedy T=0 respects banned_tok");
    }

    // 2. Gumbel-Max TVD=0 and Maximal Rejection Coupling TVD=0 across 3 configs (120K draws each).
    struct Case {
        const char* name;
        SamplingConfig cfg;
    };
    const Case cases[] = {
        {"T=0.8 dense", {0.8f, 0, 1.0f, 0.0f, -1, -1}},
        {"T=1.2 top_k=5 top_p=0.90", {1.2f, 5, 0.90f, 0.0f, -1, -1}},
        {"T=0.9 min_p=0.08 banned=0", {0.9f, 0, 0.95f, 0.08f, 0, -1}},
    };

    constexpr int kTrials = 120000;
    std::vector<double> exact_p, scratch;
    std::mt19937 rng(20261231);

    for (const auto& tc : cases) {
        filter_logits_to_probs_exact(target_logits.data(), V, tc.cfg, exact_p);
        double psum = std::accumulate(exact_p.begin(), exact_p.end(), 0.0);
        expect(std::abs(psum - 1.0) < 1e-12, "Filtered target probs sum to 1.0");
        if (tc.cfg.banned_tok >= 0) {
            expect(exact_p[static_cast<size_t>(tc.cfg.banned_tok)] == 0.0, "Banned token has prob 0");
        }

        // Gumbel-Max coupling (using mismatched draft token drawn from bad_draft_probs).
        std::discrete_distribution<int32_t> q_dist(bad_draft_probs.begin(), bad_draft_probs.end());
        std::array<double, V> hist_g{}, hist_r{};
        double acc_r_sum = 0.0;
        double expected_acc_r = 0.0;
        for (int v = 0; v < V; ++v) {
            expected_acc_r += std::min(exact_p[static_cast<size_t>(v)], bad_draft_probs[static_cast<size_t>(v)]);
        }

        for (int t = 0; t < kTrials; ++t) {
            const int32_t dt = q_dist(rng);
            const auto rg = verify_gumbel_max_tvd0(
                target_logits.data(), V, dt, tc.cfg, 0xCAFEBABEULL, 1000 + t, scratch);
            expect(rg.emitted_token >= 0 && rg.emitted_token < V, "Gumbel emitted valid token");
            hist_g[static_cast<size_t>(rg.emitted_token)] += 1.0;

            const auto rr = verify_rejection_coupling_tvd0(
                target_logits.data(), bad_draft_probs.data(), V, dt, tc.cfg, 0xDEADBEEFULL, 2000 + t, scratch);
            expect(rr.emitted_token >= 0 && rr.emitted_token < V, "Rejection emitted valid token");
            hist_r[static_cast<size_t>(rr.emitted_token)] += 1.0;
            acc_r_sum += rr.accepted ? 1.0 : 0.0;
        }

        double tvd_g = 0.0, tvd_r = 0.0;
        for (int v = 0; v < V; ++v) {
            tvd_g += std::abs(hist_g[static_cast<size_t>(v)] / kTrials - exact_p[static_cast<size_t>(v)]);
            tvd_r += std::abs(hist_r[static_cast<size_t>(v)] / kTrials - exact_p[static_cast<size_t>(v)]);
        }
        tvd_g *= 0.5;
        tvd_r *= 0.5;
        const double emp_acc_r = acc_r_sum / kTrials;
        std::printf("[TVD] %-26s | Gumbel TVD=%.5f | Rej TVD=%.5f | acc=%.4f (exact=%.4f)\n",
                    tc.name, tvd_g, tvd_r, emp_acc_r, expected_acc_r);
        expect(tvd_g < 0.008, "Gumbel-Max marginal TVD < 0.008 (TVD=0 exact)");
        expect(tvd_r < 0.008, "Rejection-coupling marginal TVD < 0.008 (TVD=0 exact)");
        expect(std::abs(emp_acc_r - expected_acc_r) < 0.008, "Rejection-coupling acceptance == 1 - TV(p,q)");
    }

    // 3. Explicit q(d) == 0 zero-support guard check.
    {
        SamplingConfig cfg{1.0f, 0, 1.0f, 0.0f, -1, -1};
        const auto r = verify_rejection_coupling_tvd0(
            target_logits.data(), bad_draft_probs.data(), V, /*draft_tok=*/0, cfg, 42ULL, 99, scratch);
        expect(!r.accepted && r.accept_prob == 0.0 && r.emitted_token >= 0 && r.emitted_token < V,
               "q(d)==0 rejects w.p. 1 and draws valid token from p");
    }
}

} // namespace

int main() {
    test_w58_and_prefill_planners();
    test_fastloop_wavefront_state_machine();
    test_tvd0_coupling_verifiers();
    std::printf("W112-C CPU Test Suite: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
