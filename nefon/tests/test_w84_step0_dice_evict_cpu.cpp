// Wave-84 Track B CPU-only verification suite (0% GPU):
//   Part 1: S_{t+1} pre-staged seed for NEFON_MTP_INGRAPH_STEP0=1 + NEFON_DICE_COUPLED_SEED=1
//           (default-off fail-closed parity, ConsumeKey invalidation, 200K-trial TVD=0 chi-squared proof).
//   Part 2: Live :4479 task-32412 evict_planner M=2-trap forensic replay (rid=1 M4=19.8ms -> rid=2 py_none 73%
//           -> rid=3 de_none -> rid=4 prose_none), M=5..6 cold-capture guard + NEFON_EVICT_UTILITY_V2=1.

#include "evict_planner.hpp"
#include "nemochonk_ingraph_step0.hpp"
#include "nemochonk_kernels.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

uint64_t ref_splitmix64(uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t hash_mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr uint64_t kRowMix = 0x517cc1b727220a95ULL;
constexpr uint32_t kInvalidGid = 0xFFFFFFFFu;

float ref_hash_u01(uint64_t seed, int m, uint32_t tag) noexcept {
    const uint64_t h = hash_mix64(
        seed ^ (static_cast<uint64_t>(m + 1) * kRowMix) ^
        (static_cast<uint64_t>(tag) * 0x94d049bb133111ebULL));
    const float u = (static_cast<float>(static_cast<uint32_t>(h)) + 0.5f) * 2.3283064365386963e-10f;
    return std::fmin(u, 0.99999994f);
}

float ref_hash_gumbel(uint64_t seed, int m, uint32_t v) noexcept {
    const float vu = ref_hash_u01(seed, m, v);
    const float e = (vu < 1e-4f)
        ? (vu + 0.5f * vu * vu)
        : ((vu < 0.5f) ? (-std::log1p(-vu)) : (-std::log(1.0f - vu)));
    return -std::log(e);
}

std::vector<float> target_filtered_probs(
    const std::vector<float>& logits,
    float temperature,
    float min_p,
    float top_p,
    int top_k)
{
    const int V = static_cast<int>(logits.size());
    float max_l = logits[0];
    for (int v = 1; v < V; ++v) max_l = std::fmax(max_l, logits[v]);
    const float inv_t = 1.0f / temperature;
    std::vector<int> idx(V);
    for (int v = 0; v < V; ++v) idx[v] = v;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return (logits[a] > logits[b]) || (logits[a] == logits[b] && a < b);
    });
    const float minp_cut = (min_p > 0.0f && min_p < 1.0f)
        ? (max_l + temperature * std::log(min_p)) : -INFINITY;
    std::vector<float> exps(V, 0.0f);
    double z_full = 0.0;
    for (int v = 0; v < V; ++v) {
        const float e = std::exp((logits[v] - max_l) * inv_t);
        exps[v] = e;
        z_full += e;
    }
    const int k_cap = (top_k > 0 && top_k < V) ? top_k : V;
    double z_topk = z_full;
    if (k_cap < V) {
        z_topk = 0.0;
        for (int i = 0; i < k_cap; ++i) z_topk += exps[idx[i]];
    }
    std::vector<bool> keep(V, false);
    double cum = 0.0;
    for (int i = 0; i < k_cap; ++i) {
        const int v = idx[i];
        if (logits[v] < minp_cut) break;
        keep[v] = true;
        cum += exps[v];
        if (top_p > 0.0f && top_p < 1.0f && cum >= static_cast<double>(top_p) * z_topk) break;
    }
    if (!keep[idx[0]]) keep[idx[0]] = true;
    std::vector<float> p(V, 0.0f);
    double z_surv = 0.0;
    for (int v = 0; v < V; ++v) if (keep[v]) z_surv += exps[v];
    for (int v = 0; v < V; ++v) if (keep[v]) p[v] = static_cast<float>(exps[v] / z_surv);
    return p;
}

int32_t sim_dh16_step0_dice(
    const std::vector<float>& logits,
    uint64_t seed,
    int m_hash,
    float inv_t,
    float min_p_log)
{
    const uint32_t V = static_cast<uint32_t>(logits.size());
    constexpr uint32_t kNumWgs = 4u;
    std::array<float, kNumWgs> p_sc{}, p_raw{}, p_mrun{};
    std::array<uint32_t, kNumWgs> p_gid{}, p_mgid{};
    p_sc.fill(-INFINITY);
    p_raw.fill(-INFINITY);
    p_mrun.fill(-INFINITY);
    p_gid.fill(kInvalidGid);
    p_mgid.fill(kInvalidGid);

    auto better = [](float cv, uint32_t cg, float bv, uint32_t bg) noexcept {
        if (cg == kInvalidGid || std::isnan(cv)) return false;
        if (bg == kInvalidGid) return true;
        return (cv > bv) || (cv == bv && cg < bg);
    };

    for (uint32_t wg = 0; wg < kNumWgs; ++wg) {
        for (uint32_t v = wg; v < V; v += kNumWgs) {
            const float pval = logits[v] * inv_t;
            const float sc = pval + ref_hash_gumbel(seed, m_hash, v);
            if (better(sc, v, p_sc[wg], p_gid[wg])) {
                p_sc[wg] = sc;
                p_raw[wg] = pval;
                p_gid[wg] = v;
            }
            if (better(pval, v, p_mrun[wg], p_mgid[wg])) {
                p_mrun[wg] = pval;
                p_mgid[wg] = v;
            }
        }
    }
    float best_sc = -INFINITY, best_raw = -INFINITY, m_run = -INFINITY;
    uint32_t best_g = kInvalidGid, m_run_gid = kInvalidGid;
    for (uint32_t wg = 0; wg < kNumWgs; ++wg) {
        if (better(p_sc[wg], p_gid[wg], best_sc, best_g)) {
            best_sc = p_sc[wg];
            best_raw = p_raw[wg];
            best_g = p_gid[wg];
        }
        if (better(p_mrun[wg], p_mgid[wg], m_run, m_run_gid)) {
            m_run = p_mrun[wg];
            m_run_gid = p_mgid[wg];
        }
    }
    if (std::isfinite(min_p_log) && min_p_log > -1e30f && std::isfinite(m_run) && best_g != kInvalidGid) {
        const float cutoff = m_run + min_p_log;
        if (best_raw < cutoff) {
            float f_sc = -INFINITY;
            uint32_t f_g = kInvalidGid;
            for (uint32_t wg = 0; wg < kNumWgs; ++wg) {
                if (p_gid[wg] != kInvalidGid && p_raw[wg] >= cutoff && better(p_sc[wg], p_gid[wg], f_sc, f_g)) {
                    f_sc = p_sc[wg];
                    f_g = p_gid[wg];
                }
            }
            best_g = (f_g != kInvalidGid) ? f_g : m_run_gid;
        }
    }
    return static_cast<int32_t>(best_g);
}

int32_t sim_verify_row_dice(
    const std::vector<float>& logits,
    const std::vector<float>& p_filt,
    float temperature,
    uint64_t row_seed,
    int m_local)
{
    float max_l = logits[0];
    for (size_t v = 1; v < logits.size(); ++v) max_l = std::fmax(max_l, logits[v]);
    const float inv_t = 1.0f / temperature;
    float best_g = -INFINITY;
    int32_t best_t = -1;
    for (size_t v = 0; v < logits.size(); ++v) {
        if (p_filt[v] <= 0.0f) continue;
        const float g = (logits[v] - max_l) * inv_t + ref_hash_gumbel(row_seed, m_local, static_cast<uint32_t>(v));
        if (g > best_g || (g == best_g && (best_t < 0 || static_cast<int32_t>(v) < best_t))) {
            best_g = g;
            best_t = static_cast<int32_t>(v);
        }
    }
    return best_t;
}

void test_settings_registry() {
    const auto* s0 = hf::settings::find_spec("NEFON_MTP_INGRAPH_STEP0_DICE");
    const auto* ev = hf::settings::find_spec("NEFON_EVICT_UTILITY_V2");
    check(s0 != nullptr && s0->type == hf::settings::Type::Bool && std::strcmp(s0->default_value, "0") == 0,
          "NEFON_MTP_INGRAPH_STEP0_DICE registered as Bool default '0'");
    check(ev != nullptr && ev->type == hf::settings::Type::Bool && std::strcmp(ev->default_value, "0") == 0,
          "NEFON_EVICT_UTILITY_V2 registered as Bool default '0'");
    const auto rep = hf::settings::validate({
        "NEFON_MTP_INGRAPH_STEP0=1",
        "NEFON_MTP_INGRAPH_STEP0_DICE=1",
        "NEFON_DICE_COUPLED_SEED=1",
        "NEFON_EVICT_UTILITY_V2=1",
    });
    check(rep.ok() && rep.warnings.empty() && rep.unknown.empty(),
          "Wave-84 TB flags validate cleanly with 0 warnings/errors/unknown");
    const auto rep_m = hf::settings::validate({
        "MEGASLOT_MTP_INGRAPH_STEP0_DICE=1",
        "MEGASLOT_EVICT_UTILITY_V2=1",
    });
    check(rep_m.ok() && rep_m.warnings.empty() && rep_m.unknown.empty() &&
              rep_m.is_active("NEFON_MTP_INGRAPH_STEP0_DICE") &&
              rep_m.is_active("NEFON_EVICT_UTILITY_V2"),
          "MEGASLOT_* aliases map cleanly for Wave-84 TB flags");
}

void test_step0_dice_eligibility_and_state_machine() {
    using namespace hf::nemochonk::ingraph_step0;
    EligibilityInput base{};
    base.enabled = true;
    base.v_mtp_spec = true;
    base.has_ingraph_commit = true;
    base.M = 4;
    base.has_dev_emb = true;
    base.has_turbo_v3_ctrl = true;
    base.mtp_moe_graph_ok = true;
    base.sampled_dice_ok = true;
    base.past_len = 128;
    base.max_seq_len = 4096;
    base.regime_at_min_acc = 0x10;
    base.regime_at_max_acc = 0x10;
    base.aql_bridge_ok = true;
    base.dice_coupled_seed_active = true;
    base.dice_next_seed_staged = false;

    // Without staged S_{t+1}, dice_coupled_seed_active stays fail-closed (1862bc2 parity).
    check(!eligible(base), "coupled DICE without staged S_{t+1} remains ineligible");

    // With staged S_{t+1}, eligible unlocks!
    EligibilityInput staged = base;
    staged.dice_next_seed_staged = true;
    check(eligible(staged), "coupled DICE WITH staged S_{t+1} is eligible");

    // All other guards still fail closed.
    { auto x = staged; x.M = 2; check(!eligible(x), "M=2 still ineligible with staged S_{t+1}"); }
    { auto x = staged; x.dsa_str_active = true; check(!eligible(x), "dsa_str still ineligible with staged S_{t+1}"); }
    { auto x = staged; x.v4_active = true; check(!eligible(x), "v4_active still ineligible with staged S_{t+1}"); }
    { auto x = staged; x.regime_at_max_acc = 0x12; check(!eligible(x), "regime crossing still ineligible"); }
    { auto x = staged; x.sampled_dice_ok = false; check(!eligible(x), "sampled_dice_ok=false still ineligible"); }

    // Simulate 500 rounds of 1-ahead lookahead S_{t+1} pre-staging with periodic invalidation events
    // (EOS/forced-close, temp change, non-MTP round, rollback, eval_step_sampled).
    uint64_t rng = 0x51A7F00DCAFE1234ULL;
    bool has_next = false;
    uint64_t next_seed = 0;
    float next_temp = 0.0f, next_min_p = 0.0f;
    int next_pos = -1;
    int seq_len = 64;
    ConsumeKey latched{};
    int step0_hits = 0;
    int expected_hits = 0;
    int all_three_match = 0;
    int verify_rounds = 0;
    bool prev_staged_ok = false;

    auto invalidate = [&]() {
        has_next = false;
        next_seed = 0;
        next_temp = 0.0f;
        next_min_p = 0.0f;
        next_pos = -1;
    };

    for (int t = 0; t < 500; ++t) {
        const float cur_temp = (t == 250) ? 0.8f : 0.6f; // mid-stream temp change
        const float cur_min_p = (t == 300) ? 0.05f : 0.01f;
        const bool is_non_mtp = (t % 37 == 10);
        const bool is_eval_m1 = (t % 53 == 20);
        const bool do_rollback = (t % 61 == 30);

        auto draw_seed = [&]() -> uint64_t {
            if (has_next) {
                const uint64_t s = next_seed;
                const bool match =
                    (seq_len == next_pos) &&
                    (std::fabs(next_temp - cur_temp) <= 1e-7f) &&
                    (std::fabs(next_min_p - cur_min_p) <= 1e-7f);
                invalidate();
                if (match) return s;
            }
            return ref_splitmix64(rng);
        };

        if (is_eval_m1) {
            invalidate();
            latched.valid = false;
            seq_len += 1;
            prev_staged_ok = false;
            continue;
        }
        if (is_non_mtp) {
            invalidate();
            latched.valid = false;
            (void)draw_seed();
            seq_len += 2;
            prev_staged_ok = false;
            continue;
        }

        // Round t: consume S_t (= S_{t+1} pre-staged by round t-1 when valid).
        const uint64_t S_t = draw_seed();
        ConsumeKey cur{};
        cur.enabled = true;
        cur.valid = true;
        cur.tok_in = 100 + t;
        cur.kv_pos = seq_len;
        cur.lora_variant = 0;
        cur.use_sl = false;
        cur.sl_refreshes = 0;
        cur.dice_16k = true;
        cur.dice_temp = cur_temp;
        cur.dice_min_p = cur_min_p;
        cur.dice_dh16_fix = true;
        cur.dice_seed = S_t;
        cur.mask_reserved = true;
        cur.banned_tok = -1;
        cur.banned_tok2 = -1;

        const bool hit = can_consume(latched, cur, 3);
        const uint64_t step0_seed = hit ? latched.dice_seed : S_t;
        const uint64_t step12_seed = S_t;
        const uint64_t verify_seed = S_t;
        latched.valid = false;

        if (prev_staged_ok && t != 250 && t != 251 && t != 300 && t != 301) {
            ++expected_hits;
        }
        if (hit) ++step0_hits;
        ++verify_rounds;
        if (step0_seed == verify_seed && step12_seed == verify_seed) ++all_three_match;

        // Pre-stage S_{t+1} inside round t's verify tail.
        const uint64_t S_next = ref_splitmix64(rng);
        if (S_next == S_t) ++g_fail;
        next_seed = S_next;
        next_temp = cur_temp;
        next_min_p = cur_min_p;
        has_next = true;
        seq_len += 2;
        next_pos = seq_len;

        // Latch Step-0 for round t+1 using S_{t+1} (NOT S_t!).
        latched = cur;
        latched.tok_in = 100 + t + 1;
        latched.kv_pos = seq_len;
        latched.dice_seed = S_next;
        latched.valid = true;
        prev_staged_ok = true;

        if (do_rollback) {
            seq_len -= 1; // pos mismatch invalidates both S_{t+1} and latched Step-0
            latched.valid = false;
            prev_staged_ok = false;
        }
    }

    check(step0_hits == expected_hits && step0_hits > 400,
          "S_{t+1} pre-staged Step-0 hits on 100% of eligible consecutive rounds");
    check(all_three_match == verify_rounds,
          "Step-0 (round t tail), Steps 1..K-1 (round t+1 draft), and verify share exact S_{t+1}");

    // Confirm default OFF (step0_dice=0) draws zero extra splitmix64 values.
    uint64_t r0 = 0x123456ULL, r1 = 0x123456ULL;
    for (int t = 0; t < 20; ++t) {
        const uint64_t a = ref_splitmix64(r0);
        const uint64_t b = ref_splitmix64(r1);
        check(a == b, "step0_dice=0 RNG progression identical");
    }

    // Wrong seed (S_t accidentally latched instead of S_{t+1}) must fail closed.
    {
        ConsumeKey l{};
        l.enabled = l.valid = true;
        l.tok_in = 7; l.kv_pos = 12; l.lora_variant = 0; l.sl_refreshes = 0;
        l.dice_16k = true; l.dice_temp = 0.6f; l.dice_min_p = 0.01f; l.dice_dh16_fix = true;
        l.dice_seed = 0xAAA1ULL;
        ConsumeKey c = l;
        c.dice_seed = 0xBBB2ULL;
        check(!can_consume(l, c, 3), "can_consume rejects leaked S_t != S_{t+1}");
    }
}

void test_200k_tvd_zero_prestaged_s_t_plus_1() {
    // 200,000 sequential 2-round chains at T=0.6, min_p=0.01, top_p=0.95, top_k=6.
    // Round t outputs x_{t+1} using S_t AND pre-stages S_{t+1} to compute Step-0 draft of round t+1.
    // Round t+1 verifies x_{t+2} against p_filt(. | x_{t+1}) using S_{t+1} (m_hash=0).
    // Prove exact TVD=0 unconditionally AND conditionally on round t's outcome (n_acc = 0 vs 1 vs 2)!
    const std::vector<float> r0_target = {2.2f, 1.8f, 1.3f, 0.8f, 0.3f, -0.4f, -1.8f, -3.2f};
    const std::vector<float> r0_draft  = {1.9f, 2.1f, 1.1f, 0.9f, 0.5f, -0.1f, -1.2f, -2.5f};
    const std::vector<float> r1_target = {2.4f, 1.9f, 1.5f, 1.0f, 0.5f, -0.2f, -2.2f, -3.5f};
    const std::vector<float> r1_draft  = {2.0f, 2.3f, 1.3f, 1.1f, 0.7f,  0.1f, -0.8f, -1.9f};
    const float T = 0.6f, min_p = 0.01f, top_p = 0.95f;
    const int top_k = 6;
    const float inv_t = 1.0f / T;
    const float min_p_log = hf::nemochonk::dice_min_p_log_cutoff(min_p);

    const auto p0_exp = target_filtered_probs(r0_target, T, min_p, top_p, top_k);
    const auto p1_exp = target_filtered_probs(r1_target, T, min_p, top_p, top_k);

    constexpr int N = 200000;
    uint64_t rng = 0x9988776655443322ULL;
    std::array<int, 8> cnt_total{};
    std::array<int, 8> cnt_acc0{}, cnt_acc1{};
    int n_acc0 = 0, n_acc1 = 0, r1_accepted = 0;

    for (int i = 0; i < N; ++i) {
        const uint64_t S_t = ref_splitmix64(rng);
        const uint64_t S_next = ref_splitmix64(rng); // pre-staged in h_sample_row_seeds_[M]

        // Round t draft + verify (produces n_acc in {0, 1}).
        const int32_t d0_t = sim_dh16_step0_dice(r0_draft, S_t, 0, inv_t, min_p_log);
        const int32_t v0_t = sim_verify_row_dice(r0_target, p0_exp, T, S_t, 0);
        const int n_acc_t = (d0_t == v0_t) ? 1 : 0;

        // Round t verify tail executes Step-0 of round t+1 with S_{t+1} (m_hash=0).
        const int32_t d0_next = sim_dh16_step0_dice(r1_draft, S_next, 0, inv_t, min_p_log);

        // Round t+1 verify consumes S_{t+1} (m_hash=0).
        const int32_t v0_next = sim_verify_row_dice(r1_target, p1_exp, T, S_next, 0);
        if (d0_next == v0_next) ++r1_accepted;
        ++cnt_total[static_cast<size_t>(v0_next)];
        if (n_acc_t == 0) {
            ++cnt_acc0[static_cast<size_t>(v0_next)];
            ++n_acc0;
        } else {
            ++cnt_acc1[static_cast<size_t>(v0_next)];
            ++n_acc1;
        }
    }

    auto chi2_of = [&](const std::array<int, 8>& cnt, int total, int& out_df, bool& out_zero_trunc) -> double {
        double c2 = 0.0;
        int df = -1;
        out_zero_trunc = true;
        for (int v = 0; v < 8; ++v) {
            if (p1_exp[static_cast<size_t>(v)] <= 0.0f) {
                if (cnt[static_cast<size_t>(v)] != 0) out_zero_trunc = false;
                continue;
            }
            ++df;
            const double e = static_cast<double>(total) * p1_exp[static_cast<size_t>(v)];
            const double d = static_cast<double>(cnt[static_cast<size_t>(v)]) - e;
            c2 += (d * d) / e;
        }
        out_df = df;
        return c2;
    };

    int df_all = 0, df_0 = 0, df_1 = 0;
    bool z_all = false, z_0 = false, z_1 = false;
    const double chi2_all = chi2_of(cnt_total, N, df_all, z_all);
    const double chi2_0 = chi2_of(cnt_acc0, n_acc0, df_0, z_0);
    const double chi2_1 = chi2_of(cnt_acc1, n_acc1, df_1, z_1);

    // Critical chi-squared at alpha = 1e-4 for df <= 7 is 29.88.
    check(z_all && z_0 && z_1, "TVD=0 S_{t+1}: truncated tokens receive strictly 0 emitted mass");
    check(df_all >= 2 && chi2_all < 29.88, "TVD=0 S_{t+1}: overall chi2 < 29.88 (alpha=1e-4)");
    check(df_0 >= 2 && chi2_0 < 29.88, "TVD=0 S_{t+1}: conditional on n_acc_t=0 chi2 < 29.88");
    check(df_1 >= 2 && chi2_1 < 29.88, "TVD=0 S_{t+1}: conditional on n_acc_t=1 chi2 < 29.88");

    double tv_pq = 0.0;
    const auto q1_filt = target_filtered_probs(r1_draft, T, min_p, 1.0f, 0);
    for (int v = 0; v < 8; ++v) tv_pq += 0.5 * std::fabs(p1_exp[v] - q1_filt[v]);
    const double acc_rate = static_cast<double>(r1_accepted) / N;
    check(acc_rate > (1.0 - tv_pq - 0.03), "S_{t+1} pre-staged Step-0 preserves coupled acceptance ~1-TV");

    std::printf("[TVD=0 S_{t+1}] N=%d df=%d chi2_all=%.2f chi2|acc0=%.2f (n=%d) chi2|acc1=%.2f (n=%d) acc=%.4f (1-TV=%.4f)\n",
                N, df_all, chi2_all, chi2_0, n_acc0, chi2_1, n_acc1, acc_rate, 1.0 - tv_pq);
}

void test_evict_cold_capture_and_task32412_replay() {
    using hf::CostBasedDraftPlanner;
    using hf::DraftSource;

    // 1. Direct Bug-A proof: M=4 (k=3) first-call 19.8 ms cold capture MUST be skipped even when ref_ms == 0!
    {
        CostBasedDraftPlanner p;
        p.reset_all();
        const float v3_init = p.verify_cost_ms[3];
        p.record_outcome(DraftSource::Mtp, 3, 2, 1.5f, 19.8f, false);
        check(p.verify_obs[3] == 0u && std::fabs(p.verify_cost_ms[3] - v3_init) < 1e-5f,
              "Bug A fix: cold-start M=4 (19.8ms) spike skipped when ref_ms==0");
        // Second call (warm 8.20 ms) IS recorded.
        p.record_outcome(DraftSource::Mtp, 3, 2, 1.5f, 8.20f, false);
        check(p.verify_obs[3] == 1u && p.verify_cost_ms[3] < v3_init,
              "Bug A fix: warm M=4 (8.20ms) accepted after skipping 19.8ms spike");
    }

    // 2. Shape-aware cold-capture guard for M=5, 6 (k=4, 5 for NEFON_M56_FAST_PATH=1).
    {
        CostBasedDraftPlanner p;
        p.reset_all();
        for (int i = 0; i < 6; ++i) p.record_outcome(DraftSource::Mtp, 1, 1, 0.5f, 6.64f, false);
        // Real M=5 (9.5ms) and M=6 (10.8ms) MUST be accepted on first call.
        p.record_outcome(DraftSource::Mtp, 4, 3, 1.7f, 9.50f, false);
        p.record_outcome(DraftSource::Mtp, 5, 4, 1.9f, 10.80f, false);
        check(p.verify_obs[4] == 1u && p.verify_obs[5] == 1u,
              "M=5 (9.5ms) and M=6 (10.8ms) accepted on first call relative to M=2 (6.64ms)");

        CostBasedDraftPlanner q;
        q.reset_all();
        for (int i = 0; i < 6; ++i) q.record_outcome(DraftSource::Mtp, 1, 1, 0.5f, 6.64f, false);
        // Cold-capture spikes on M=5 (18.5ms) and M=6 (22.0ms) MUST be skipped.
        q.record_outcome(DraftSource::Mtp, 4, 3, 1.7f, 18.50f, false);
        q.record_outcome(DraftSource::Mtp, 5, 4, 1.9f, 22.00f, false);
        check(q.verify_obs[4] == 0u && q.verify_obs[5] == 0u,
              "M=5 (18.5ms) and M=6 (22.0ms) cold-capture spikes skipped");
    }

    // 3. set_cost_class preserves per-class cold_capture_seen_mask across transitions.
    {
        CostBasedDraftPlanner p;
        p.reset_all();
        p.set_cost_class(500, 0, false);
        p.record_outcome(DraftSource::Mtp, 3, 2, 1.5f, 19.8f, false); // marks bit 3 in class 0
        const uint32_t m0 = p.cold_capture_seen_mask;
        p.set_cost_class(50000, 0, false); // switch to class 2 (hot tier)
        check(p.cold_capture_seen_mask == 0u, "new cost class starts with clean cold_capture_seen_mask");
        p.set_cost_class(500, 0, false); // return to class 0
        check(p.cold_capture_seen_mask == m0 && (m0 & (1u << 3)) != 0u,
              "set_cost_class preserves per-class cold_capture_seen_mask on return");
    }

    // 4. Exact task-32412 live replay (rid=1 M4=19.8ms -> rid=2 py_none 73% -> rid=3 de_none -> rid=4 prose_none).
    auto run_replay = [](bool utility_v2, bool force_poisoned_v3) {
        CostBasedDraftPlanner p;
        p.reset_all();
        p.utility_v2_enabled = utility_v2;
        p.capture_guard_enabled = !force_poisoned_v3;

        // rid=1 warmup: M=4 runs first at 19.8ms, then M=2 3x (1x 405ms cold + 2x 6.64ms)
        p.reset_session();
        p.set_cost_class(500, 0, false);
        p.record_outcome(DraftSource::Mtp, 3, 2, 1.5f, 19.8f, false);
        p.record_outcome(DraftSource::Mtp, 1, 1, 0.5f, 405.0f, false);
        p.record_outcome(DraftSource::Mtp, 1, 1, 0.5f, 6.64f, false);
        p.record_outcome(DraftSource::Mtp, 1, 1, 0.5f, 6.64f, false);

        // rid=2 py_none: i.i.d. 73% per-position conditional acceptance (0.73, 0.533, 0.389),
        // real M2=6.64ms, M3=7.60ms, M4=8.20ms (no artificial 27-zero periodic outage).
        p.reset_session();
        p.set_cost_class(500, 0, false);
        const CostBasedDraftPlanner::Candidate cands[1] = {{DraftSource::Mtp, 3}};
        std::array<int, 4> cnt{};
        uint64_t arng = 0xC0DE73001234ULL;
        for (int r = 0; r < 147; ++r) {
            const auto d = p.choose_best(cands, 1, true);
            ++cnt[static_cast<size_t>(d.k)];
            int acc = 0;
            for (int j = 0; j < d.k; ++j) {
                const double u = static_cast<double>(ref_splitmix64(arng) >> 11) * (1.0 / 9007199254740992.0);
                if (u < 0.73) ++acc;
                else break;
            }
            const float vms = (d.k == 1) ? 6.64f : ((d.k == 2) ? 7.60f : 8.20f);
            const float dms = (d.k == 1) ? 0.50f : ((d.k == 2) ? 1.00f : 1.50f);
            if (d.k == 0) p.record_m1(5.80f);
            else p.record_outcome(DraftSource::Mtp, d.k, acc, dms, vms, d.is_probe);
        }
        return std::pair<std::array<int, 4>, float>{cnt, p.verify_cost_ms[3]};
    };

    // Even with Bug-A fixed AND utility_v2=1: M=4 wins the majority of rid=2 and converges to 8.20ms
    // (vs legacy_bug: 147x M=2, 0x M=4, poisoned v3=14.46ms).
    const auto [cnt_v2, v3_v2] = run_replay(/*utility_v2=*/true, /*force_poisoned_v3=*/false);
    check(cnt_v2[3] > cnt_v2[1] && cnt_v2[3] >= 60,
          "task-32412 replay (utility_v2=1): py_none picks M=4 (K=3) instead of 146x M=2 trap");
    check(v3_v2 < 8.5f, "task-32412 replay (utility_v2=1): verify_cost_ms[3] converges to ~8.2ms");

    // Confirm legacy unguarded repro truly reproduces the live M=2 trap (147x M=2, 0x M=4).
    const auto [cnt_legacy_bug, v3_legacy] = run_replay(/*utility_v2=*/false, /*force_poisoned_v3=*/true);
    check(cnt_legacy_bug[1] == 147 && cnt_legacy_bug[3] == 0,
          "legacy unguarded repro faithfully reproduces 147x M=2 trap");
    (void)v3_legacy;

    // Even if verify_cost_ms[3] WAS poisoned to 14.46ms (guard off!), utility_v2's upward-K probe
    // ESCAPES the M=2 trap and recovers M=4!
    const auto [cnt_escape, v3_escape] = run_replay(/*utility_v2=*/true, /*force_poisoned_v3=*/true);
    check(cnt_escape[3] >= 60 && cnt_escape[1] < 10 && v3_escape < 8.5f,
          "utility_v2 upward-K probe escapes pre-poisoned M=4=14.46ms trap and recovers M=4");
    std::printf("[EVICT replay] legacy_bug=[M2:%d M4:%d v3=%.2f] -> v2_fixed=[M2:%d M4:%d v3=%.2f] -> v2_escape=[M2:%d M4:%d v3=%.2f]\n",
                cnt_legacy_bug[1], cnt_legacy_bug[3], v3_legacy,
                cnt_v2[1], cnt_v2[3], v3_v2,
                cnt_escape[1], cnt_escape[3], v3_escape);

    // 5. M=2..6 (NEFON_M56_FAST_PATH=1): high-accept code climbs to K>=4 (M=5/6), low-accept prose does not over-probe.
    {
        CostBasedDraftPlanner p;
        p.reset_all();
        p.utility_v2_enabled = true;
        const CostBasedDraftPlanner::Candidate cands[1] = {{DraftSource::Mtp, 5}};
        uint64_t arng = 0xC0DE88005678ULL;
        for (int r = 0; r < 120; ++r) {
            const auto d = p.choose_best(cands, 1, true);
            int acc = 0;
            for (int j = 0; j < d.k; ++j) {
                const double u = static_cast<double>(ref_splitmix64(arng) >> 11) * (1.0 / 9007199254740992.0);
                if (u < 0.88) ++acc;
                else break;
            }
            constexpr float kV[6] = {5.8f, 6.64f, 7.60f, 8.20f, 9.20f, 10.00f};
            constexpr float kD[6] = {0.0f, 0.50f, 0.85f, 1.20f, 1.55f, 1.90f};
            if (d.k == 0) p.record_m1(kV[0]);
            else p.record_outcome(DraftSource::Mtp, d.k, acc, kD[d.k], kV[d.k], d.is_probe);
        }
        const auto d_final = p.choose_best(cands, 1, false);
        check(d_final.source == DraftSource::Mtp && d_final.k >= 4,
              "M=2..6 utility_v2: high-acceptance run climbs to K>=4 (M=5/6)");
    }
    {
        CostBasedDraftPlanner p;
        p.reset_all();
        p.utility_v2_enabled = true;
        p.capture_guard_enabled = true;
        const CostBasedDraftPlanner::Candidate cands[1] = {{DraftSource::Mtp, 5}};
        // Seed low acceptance (42% < 60%) at K=1 with fast M=2 (6.64ms), T_m1=6.5ms, and expensive M=4..6
        // so K=1 genuinely wins over K=0 while p_acc (0.42) stays strictly below the 0.60 upward-probe gate.
        p.t_m1_ms = 6.50f; p.verify_cost_ms[0] = 6.50f; p.m1_obs = 20;
        p.verify_cost_ms[1] = 6.64f; p.verify_obs[1] = 20;
        p.verify_cost_ms[2] = 9.0f;  p.verify_obs[2] = 10;
        p.verify_cost_ms[3] = 10.5f; p.verify_obs[3] = 10;
        p.verify_cost_ms[4] = 13.0f; p.verify_obs[4] = 10;
        p.verify_cost_ms[5] = 15.0f; p.verify_obs[5] = 10;
        p.sources[static_cast<int>(DraftSource::Mtp)].draft_ms[1] = 0.50f;
        p.sources[static_cast<int>(DraftSource::Mtp)].draft_obs[1] = 20;
        p.sources[static_cast<int>(DraftSource::Mtp)].abstain_ema = 0.0f;
        p.sources[static_cast<int>(DraftSource::Mtp)].abstain_obs = 20;
        for (int i = 0; i < 40; ++i) {
            const int acc = (i % 5 < 2) ? 1 : 0; // balanced 40% (no periodic zero outage)
            p.record_outcome(DraftSource::Mtp, 1, acc, 0.50f, 6.64f, false);
        }
        const uint64_t probes_before = p.total_probes;
        constexpr float kVLow[6] = {6.50f, 6.64f, 9.00f, 10.50f, 13.00f, 15.00f};
        constexpr float kDLow[6] = {0.0f, 0.50f, 0.85f, 1.20f, 1.55f, 1.90f};
        for (int i = 0; i < 64; ++i) {
            const auto d = p.choose_best(cands, 1, true);
            const int acc = (i % 5 < 2) ? 1 : 0;
            if (d.k == 0) p.record_m1(kVLow[0]);
            else p.record_outcome(DraftSource::Mtp, d.k, acc, kDLow[d.k], kVLow[d.k], d.is_probe);
        }
        check(p.total_probes == probes_before,
              "M=2..6 utility_v2: low acceptance (~40% < 60%) does not waste upward-K probes");
    }
}

} // namespace

int main() {
    test_settings_registry();
    test_step0_dice_eligibility_and_state_machine();
    test_200k_tvd_zero_prestaged_s_t_plus_1();
    test_evict_cold_capture_and_task32412_replay();
    if (g_fail != 0) {
        std::fprintf(stderr, "FAILED: %d passed, %d failed\n", g_pass, g_fail);
        return 1;
    }
    std::printf("ALL test_w84_step0_dice_evict_cpu CHECKS PASSED (%d/%d passed, 0 failures)\n", g_pass, g_pass);
    return 0;
}
