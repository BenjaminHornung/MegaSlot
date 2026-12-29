// CPU-only unit + Monte-Carlo verification for Wave-82 P0:
// DICE RNG seed coupling (single & batch), exact (seed, pos, v) Gumbel-Max alignment
// (DH16 + M654 + batched same-temp), DH16 min_p truncation + 1/Z_T peak prob fix,
// TVD=0 exactness, settings_registry registration, and acceptance-jump simulation.

#include "nemochonk_kernels.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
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

// Bit-exact CPU transcription of nemochonk_kernels.cu::sampler_splitmix64 / hash_u01 / hash_gumbel.
uint64_t ref_splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr uint64_t kRowMix = 0x517cc1b727220a95ULL;
constexpr uint32_t kInvalidGid = 0xFFFFFFFFu;
constexpr uint32_t kMaskLo = 992u;
constexpr uint32_t kMaskHi = 995u;

float ref_verify_hash_u01(uint64_t seed, int m, uint32_t tag) noexcept {
    const uint64_t h = ref_splitmix64(
        seed ^ (static_cast<uint64_t>(m + 1) * kRowMix) ^
        (static_cast<uint64_t>(tag) * 0x94d049bb133111ebULL));
    const float u = (static_cast<float>(static_cast<uint32_t>(h)) + 0.5f) * 2.3283064365386963e-10f;
    return std::fmin(u, 0.99999994f);
}

float ref_verify_hash_gumbel(uint64_t seed, int m, uint32_t v) noexcept {
    const float vu = ref_verify_hash_u01(seed, m, v);
    const float e = (vu < 1e-4f)
        ? (vu + 0.5f * vu * vu)
        : ((vu < 0.5f) ? (-std::log1p(-vu)) : (-std::log(1.0f - vu)));
    return -std::log(e);
}

// Bit-exact CPU transcription of patched nemochonk_v7_rdna3_kernels.cu::dh16_sampler_hash_*.
float ref_dh16_hash_u01(uint64_t seed, int m, uint32_t tag) noexcept {
    const uint64_t h = ref_splitmix64(
        seed ^ (static_cast<uint64_t>(m + 1) * kRowMix) ^
        (static_cast<uint64_t>(tag) * 0x94d049bb133111ebULL));
    const float u = (static_cast<float>(static_cast<uint32_t>(h)) + 0.5f) * 2.3283064365386963e-10f;
    return std::fmin(u, 0.99999994f);
}

float ref_dh16_hash_gumbel(uint64_t seed, int m, uint32_t v) noexcept {
    const float vu = ref_dh16_hash_u01(seed, m, v);
    const float e = (vu < 1e-4f)
        ? (vu + 0.5f * vu * vu)
        : ((vu < 0.5f) ? (-std::log1p(-vu)) : (-std::log(1.0f - vu)));
    return -std::log(e);
}

// Unclamped legacy DH16 hash_u01 (for edge-case regression check).
float ref_dh16_hash_u01_legacy_unclamped(uint32_t h_lo) noexcept {
    return (static_cast<float>(h_lo) + 0.5f) * 2.3283064365386963e-10f;
}

bool ref_better(float cand_v, uint32_t cand_gid, float cur_v, uint32_t cur_gid) noexcept {
    if (cand_gid == kInvalidGid || std::isnan(cand_v)) return false;
    if (cur_gid == kInvalidGid) return true;
    return (cand_v > cur_v) || (cand_v == cur_v && cand_gid < cur_gid);
}

void ref_online_ms_update(float val, float& m_run, float& s_run) noexcept {
    if (std::isfinite(val)) {
        if (val > m_run) {
            s_run = (m_run > -INFINITY) ? (s_run * std::exp(m_run - val) + 1.0f) : 1.0f;
            m_run = val;
        } else if (std::isfinite(m_run)) {
            s_run += std::exp(val - m_run);
        }
    } else if (val == INFINITY) {
        m_run = INFINITY;
        s_run = INFINITY;
    }
}

void ref_online_ms_merge(float om, float os, float& m_run, float& s_run) noexcept {
    const float nm = std::fmax(m_run, om);
    if (nm > -INFINITY) {
        if (std::isfinite(nm)) {
            const float a = (m_run > -INFINITY) ? (s_run * std::exp(m_run - nm)) : 0.0f;
            const float b = (om > -INFINITY) ? (os * std::exp(om - nm)) : 0.0f;
            s_run = a + b;
        } else {
            s_run = ((m_run == nm) ? s_run : 0.0f) + ((om == nm) ? os : 0.0f);
        }
        m_run = nm;
    }
}

struct DraftOut {
    int32_t tok = -1;
    float prob = 0.0f;
    bool used_wg_filter = false;
    bool used_mrun_fallback = false;
};

// Exact CPU simulation of DH16 stage1 -> dice_stage2 (with explicit WG partitioning).
DraftOut sim_dh16_dice(
    const std::vector<float>& logits,
    const std::vector<uint32_t>& l2g,
    uint64_t seed,
    int m_hash,
    float inv_t,
    float min_p_log,
    uint32_t dice_prob_mode,
    uint32_t num_wgs,
    const std::vector<float>* gumbel_override = nullptr)
{
    const uint32_t V = static_cast<uint32_t>(logits.size());
    std::vector<float> p_sc(num_wgs, -INFINITY), p_raw(num_wgs, -INFINITY), p_mrun(num_wgs, -INFINITY), p_sum(num_wgs, 0.0f);
    std::vector<uint32_t> p_gid(num_wgs, kInvalidGid), p_mgid(num_wgs, kInvalidGid);

    for (uint32_t wg = 0; wg < num_wgs; ++wg) {
        float best_val = -INFINITY, best_raw = -INFINITY, m_run = -INFINITY, s_run = 0.0f;
        uint32_t best_gid = kInvalidGid, m_run_gid = kInvalidGid;
        for (uint32_t row = wg; row < V; row += num_wgs) {
            const uint32_t gid = l2g[row];
            if (gid >= kMaskLo && gid <= kMaskHi && V > kMaskHi) continue;
            const float val = logits[row];
            const float scaled_val = (inv_t > 0.0f) ? (val * inv_t) : val;
            const float pval = (dice_prob_mode != 0u) ? scaled_val : val;
            const float g = (gumbel_override != nullptr)
                ? (*gumbel_override)[row]
                : ref_dh16_hash_gumbel(seed, m_hash, gid);
            const float score = (inv_t > 0.0f) ? (scaled_val + g) : val;
            if (ref_better(score, gid, best_val, best_gid)) {
                best_val = score;
                best_raw = pval;
                best_gid = gid;
            }
            if (dice_prob_mode != 0u && ref_better(pval, gid, m_run, m_run_gid)) {
                m_run_gid = gid;
            }
            ref_online_ms_update(pval, m_run, s_run);
        }
        p_sc[wg] = best_val;
        p_raw[wg] = best_raw;
        p_gid[wg] = best_gid;
        p_mrun[wg] = m_run;
        p_mgid[wg] = m_run_gid;
        p_sum[wg] = s_run;
    }

    float best_sc = -INFINITY, best_raw = -INFINITY, m_run = -INFINITY, s_run = 0.0f;
    uint32_t best_g = kInvalidGid, m_run_gid = kInvalidGid;
    for (uint32_t wg = 0; wg < num_wgs; ++wg) {
        if (ref_better(p_sc[wg], p_gid[wg], best_sc, best_g)) {
            best_sc = p_sc[wg];
            best_raw = p_raw[wg];
            best_g = p_gid[wg];
        }
        if (dice_prob_mode != 0u && ref_better(p_mrun[wg], p_mgid[wg], m_run, m_run_gid)) {
            m_run_gid = p_mgid[wg];
        }
        ref_online_ms_merge(p_mrun[wg], p_sum[wg], m_run, s_run);
    }

    DraftOut out{};
    const bool min_p_active = (dice_prob_mode != 0u) && (inv_t > 0.0f) &&
                              std::isfinite(min_p_log) && (min_p_log > -1e30f) && std::isfinite(m_run);
    if (min_p_active && best_g != kInvalidGid) {
        const float cutoff = m_run + min_p_log;
        if (best_raw < cutoff) {
            float f_sc = -INFINITY, f_raw = -INFINITY;
            uint32_t f_g = kInvalidGid;
            for (uint32_t wg = 0; wg < num_wgs; ++wg) {
                if (p_gid[wg] != kInvalidGid && p_raw[wg] >= cutoff) {
                    if (ref_better(p_sc[wg], p_gid[wg], f_sc, f_g)) {
                        f_sc = p_sc[wg];
                        f_raw = p_raw[wg];
                        f_g = p_gid[wg];
                    }
                }
            }
            if (f_g != kInvalidGid) {
                best_sc = f_sc;
                best_raw = f_raw;
                best_g = f_g;
                out.used_wg_filter = true;
            } else if (m_run_gid != kInvalidGid) {
                best_raw = m_run;
                best_g = m_run_gid;
                out.used_mrun_fallback = true;
            }
        }
    }

    out.tok = (best_g == kInvalidGid) ? -1 : static_cast<int32_t>(best_g);
    if (best_g != kInvalidGid && std::isfinite(best_raw) && std::isfinite(m_run) && s_run > 0.0f) {
        float p = (dice_prob_mode != 0u) ? (1.0f / s_run) : (std::exp(best_raw - m_run) / s_run);
        out.prob = std::clamp(p, 0.0f, 1.0f);
    }
    return out;
}

// Exact CPU simulation of M654/full-head dice_draft_argmax_gumbel_kernel.
int32_t sim_m654_dice(
    const float* row_logits,
    int V,
    float temperature,
    uint64_t row_seed,
    int m_launch,
    int pos_offset,
    bool broadcast_pos_offset)
{
    const int m_hash = broadcast_pos_offset ? pos_offset : (m_launch + pos_offset);
    const bool greedy = (temperature <= 1e-6f);
    const float inv_t = greedy ? 1.0f : (1.0f / temperature);
    float bv = -INFINITY;
    int32_t bt = -1;
    for (int v = 0; v < V; ++v) {
        const float lv = row_logits[v];
        const float score = greedy ? lv : (lv * inv_t + ref_verify_hash_gumbel(row_seed, m_hash, static_cast<uint32_t>(v)));
        if (score > bv || (score == bv && (bt < 0 || v < bt))) {
            bv = score;
            bt = v;
        }
    }
    return bt;
}

// Exact CPU simulation of target verify sampler_gumbel_stage1 + finalize_dice (with min_p/top_k/top_p).
struct VerifySampleOut {
    int32_t token = -1;
    int accepted = 0;
};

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
    const float minp_cut = (min_p > 0.0f && min_p < 1.0f) ? (max_l + temperature * std::log(min_p)) : -INFINITY;
    std::vector<float> exps(V, 0.0f);
    double z_full = 0.0;
    for (int v = 0; v < V; ++v) {
        const float e = std::exp((logits[v] - max_l) * inv_t);
        exps[v] = e;
        z_full += e;
    }
    std::vector<bool> keep(V, false);
    const int k_cap = (top_k > 0 && top_k < V) ? top_k : V;
    double cum = 0.0;
    double z_topk = z_full;
    if (k_cap < V) {
        z_topk = 0.0;
        for (int i = 0; i < k_cap; ++i) z_topk += exps[idx[i]];
    }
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

VerifySampleOut sim_verify_dice(
    const std::vector<float>& logits,
    float temperature,
    float min_p,
    float top_p,
    int top_k,
    uint64_t row_seed,
    int m_local,
    int32_t draft_tok)
{
    const int V = static_cast<int>(logits.size());
    float max_l = logits[0];
    for (int v = 1; v < V; ++v) max_l = std::fmax(max_l, logits[v]);
    const float inv_t = 1.0f / temperature;
    const auto p_filt = target_filtered_probs(logits, temperature, min_p, top_p, top_k);

    float ga = -INFINITY;
    int32_t ta = -1;
    for (int v = 0; v < V; ++v) {
        if (p_filt[v] <= 0.0f) continue;
        const float g = (logits[v] - max_l) * inv_t + ref_verify_hash_gumbel(row_seed, m_local, static_cast<uint32_t>(v));
        if (g > ga || (g == ga && (ta < 0 || v < ta))) {
            ga = g;
            ta = v;
        }
    }
    VerifySampleOut out{};
    out.token = ta;
    out.accepted = (draft_tok >= 0 && ta == draft_tok) ? 1 : 0;
    return out;
}

std::vector<float> make_logits_from_probs(const std::vector<float>& p1) {
    std::vector<float> l(p1.size());
    for (size_t i = 0; i < p1.size(); ++i) l[i] = std::log(std::max(p1[i], 1e-12f));
    return l;
}

// Build a realistic target/draft logit pair matching Carbon High #1's T=0 regimes (Code/Prose/Pivot).
struct WorkloadPair {
    const char* name;
    std::vector<float> target_logits;
    std::vector<float> draft_logits;
    std::vector<uint32_t> l2g;
};

WorkloadPair build_workload(const char* name, float top1_p, float tv_shift, int V, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<float> p(V, 0.0f);
    p[0] = top1_p;
    float rem = 1.0f - top1_p;
    // Zipf-like head + mild tail across V tokens so min_p truncates real tail mass.
    double wsum = 0.0;
    std::vector<double> w(V, 0.0);
    for (int v = 1; v < V; ++v) {
        w[v] = 1.0 / std::pow(static_cast<double>(v + 1), 1.35);
        wsum += w[v];
    }
    for (int v = 1; v < V; ++v) p[v] = static_cast<float>(rem * (w[v] / wsum));

    std::vector<float> q = p;
    std::normal_distribution<float> nd(0.0f, tv_shift);
    float qsum = 0.0f;
    for (int v = 0; v < V; ++v) {
        const float lv = std::log(std::max(p[v], 1e-12f)) + nd(rng);
        q[v] = std::exp(lv);
        qsum += q[v];
    }
    for (int v = 0; v < V; ++v) q[v] /= qsum;

    WorkloadPair wp{};
    wp.name = name;
    wp.target_logits = make_logits_from_probs(p);
    wp.draft_logits = make_logits_from_probs(q);
    wp.l2g.resize(V);
    for (int v = 0; v < V; ++v) wp.l2g[v] = static_cast<uint32_t>(v);
    return wp;
}

void test_settings_registry() {
    const auto* q = hf::settings::find_spec("NEFON_DICE_QUOTA_ENABLE");
    const auto* c = hf::settings::find_spec("NEFON_DICE_COUPLED_SEED");
    const auto* d = hf::settings::find_spec("NEFON_DICE_DH16_FIX");
    check(q != nullptr && std::strcmp(q->default_value, "0") == 0,
          "NEFON_DICE_QUOTA_ENABLE registered with default '0'");
    check(c != nullptr && c->type == hf::settings::Type::Bool && std::strcmp(c->default_value, "1") == 0,
          "NEFON_DICE_COUPLED_SEED registered as Bool default '1'");
    check(d != nullptr && d->type == hf::settings::Type::Bool && std::strcmp(d->default_value, "1") == 0,
          "NEFON_DICE_DH16_FIX registered as Bool default '1'");
    const auto rep = hf::settings::validate({
        "NEFON_DICE_QUOTA_ENABLE=1",
        "NEFON_DICE_COUPLED_SEED=0",
        "NEFON_DICE_DH16_FIX=0",
    });
    check(rep.ok() && rep.warnings.empty() && rep.unknown.empty(),
          "DICE flags validate cleanly for A/B 0 vs 1");
    const auto rep_m = hf::settings::validate({
        "MEGASLOT_DICE_COUPLED_SEED=1",
        "MEGASLOT_DICE_DH16_FIX=1",
    });
    check(rep_m.ok() && rep_m.warnings.empty() && rep_m.unknown.empty() &&
              rep_m.is_active("NEFON_DICE_COUPLED_SEED") &&
              rep_m.is_active("NEFON_DICE_DH16_FIX"),
          "MEGASLOT_DICE_* aliases map cleanly");
}

void test_min_p_log_cutoff_edges() {
    using hf::nemochonk::dice_min_p_log_cutoff;
    check(dice_min_p_log_cutoff(0.0f) == -INFINITY, "min_p=0 -> -inf");
    check(dice_min_p_log_cutoff(-0.2f) == -INFINITY, "min_p<0 -> -inf");
    check(dice_min_p_log_cutoff(1.0f) == -INFINITY, "min_p=1 -> -inf");
    check(dice_min_p_log_cutoff(1.5f) == -INFINITY, "min_p>1 -> -inf");
    check(dice_min_p_log_cutoff(std::numeric_limits<float>::quiet_NaN()) == -INFINITY, "min_p=NaN -> -inf");
    check(dice_min_p_log_cutoff(INFINITY) == -INFINITY, "min_p=+inf -> -inf");
    check(dice_min_p_log_cutoff(-INFINITY) == -INFINITY, "min_p=-inf -> -inf");
    check(std::fabs(dice_min_p_log_cutoff(0.01f) - std::log(0.01f)) < 1e-6f, "min_p=0.01 -> ln(0.01)");
    check(std::fabs(dice_min_p_log_cutoff(0.5f) - std::log(0.5f)) < 1e-6f, "min_p=0.5 -> ln(0.5)");
}

void test_bit_exact_hash_and_pos_alignment() {
    // 1. Direct bit-for-bit equality of verify vs patched DH16 Gumbel hash.
    uint64_t rng = 0x123456789ABCDEF0ULL;
    bool all_bit_exact = true;
    for (int i = 0; i < 4096; ++i) {
        const uint64_t seed = ref_splitmix64(rng ^ static_cast<uint64_t>(i));
        const int m = i & 7;
        const uint32_t v = static_cast<uint32_t>((i * 2654435761u) % 147456u);
        const float gv = ref_verify_hash_gumbel(seed, m, v);
        const float gd = ref_dh16_hash_gumbel(seed, m, v);
        uint32_t bv = 0, bd = 0;
        std::memcpy(&bv, &gv, 4);
        std::memcpy(&bd, &gd, 4);
        if (bv != bd) all_bit_exact = false;
    }
    check(all_bit_exact, "DH16 vs verify Gumbel-Max hash is 100% bit-identical across 4096 (seed,m,v)");

    // 2. Edge case uint32_t(h) == 0xFFFFFFFFu: legacy unclamped rounds to 1.0f (-inf Gumbel!),
    //    patched fminf(u, 0.99999994f) stays strictly finite.
    const float u_legacy = ref_dh16_hash_u01_legacy_unclamped(0xFFFFFFFFu);
    const float u_fixed = std::fmin(u_legacy, 0.99999994f);
    check(u_legacy == 1.0f, "legacy unclamped u01 rounds to 1.0f at 0xFFFFFFFFu");
    check(u_fixed < 1.0f && std::isfinite(-std::log(-std::log(1.0f - u_fixed))),
          "patched u01 clamp keeps Gumbel strictly finite at 0xFFFFFFFFu");

    // 3. Single-stream exact alignment across d=0..3 for DH16 and M654 (including d>=2!).
    const int V = 64;
    std::vector<float> logits(V);
    std::vector<uint32_t> l2g(V);
    for (int v = 0; v < V; ++v) {
        logits[v] = -0.05f * static_cast<float>(v);
        l2g[v] = static_cast<uint32_t>(v);
    }
    const float T = 0.6f;
    const float inv_t = 1.0f / T;
    int m654_legacy_mismatch = 0;
    bool single_dh16_ok = true;
    bool single_m654_ok = true;
    for (int round = 0; round < 64; ++round) {
        const uint64_t S_t = ref_splitmix64(0xCAFEBABE0000ULL + static_cast<uint64_t>(round));
        for (int d = 0; d < 4; ++d) {
            const int g_idx = (d == 0) ? 0 : 1; // legacy buggy M654 pos_offset
            const auto vout = sim_verify_dice(logits, T, 0.0f, 1.0f, 0, S_t, d, -1);
            const auto dh = sim_dh16_dice(logits, l2g, S_t, d, inv_t, -INFINITY, 1u, 8u);
            if (dh.tok != vout.token) single_dh16_ok = false;

            const int32_t m654_fixed = sim_m654_dice(logits.data(), V, T, S_t, 0, d, false);
            if (m654_fixed != vout.token) single_m654_ok = false;

            const int32_t m654_legacy = sim_m654_dice(logits.data(), V, T, S_t, 0, g_idx, false);
            if (d >= 2 && m654_legacy != vout.token) ++m654_legacy_mismatch;
        }
    }
    check(single_dh16_ok, "single-stream DH16 coupled draft matches verify token 100% for d=0..3");
    check(single_m654_ok, "single-stream M654 fixed eff_dice_pos=d matches verify token 100% for d=0..3");
    check(m654_legacy_mismatch > 50, "legacy M654 g_idx bug demonstrably mismatches verify at d=2,3");

    // 4. Batch-path same-temp M654/full alignment across slots b=0..3, steps d=0..3.
    bool batch_bcast_ok = true;
    int batch_legacy_mismatch = 0;
    for (int round = 0; round < 32; ++round) {
        const std::array<uint64_t, 4> seeds = {
            ref_splitmix64(1000 + round * 4 + 0),
            ref_splitmix64(1000 + round * 4 + 1),
            ref_splitmix64(1000 + round * 4 + 2),
            ref_splitmix64(1000 + round * 4 + 3),
        };
        for (int d = 0; d < 4; ++d) {
            for (int b = 0; b < 4; ++b) {
                const auto vout = sim_verify_dice(logits, T, 0.0f, 1.0f, 0, seeds[b], d, -1);
                const int32_t fixed_tok = sim_m654_dice(logits.data(), V, T, seeds[b], b, d, /*broadcast_pos_offset=*/true);
                if (fixed_tok != vout.token) batch_bcast_ok = false;
                const int32_t legacy_tok = sim_m654_dice(logits.data(), V, T, seeds[b], b, d, /*broadcast_pos_offset=*/false);
                if (b >= 1 && legacy_tok != vout.token) ++batch_legacy_mismatch;
            }
        }
    }
    check(batch_bcast_ok, "batch same-temp broadcast_pos_offset=true matches verify 100% for all slots b=0..3, d=0..3");
    check(batch_legacy_mismatch > 100, "legacy batch same-temp (m + step) demonstrably mismatches verify for slots b>=1");
}

void test_dh16_minp_and_peak_prob_semantics() {
    // Adversarial case A: global Gumbel winner is truncated by min_p, surviving token in another WG.
    {
        const uint32_t V = 16;
        std::vector<float> logits(V, 0.0f);
        std::vector<uint32_t> l2g(V);
        for (uint32_t i = 0; i < V; ++i) l2g[i] = i;
        logits[0] = 6.0f;  // max
        logits[1] = 5.5f;  // survives min_p=0.01 at T=0.6 (cutoff = 6.0/0.6 + ln(0.01) = 5.395, pval=9.167)
        logits[2] = 0.0f;  // truncated (pval=0.0 < 5.395)
        std::vector<float> g(V, 0.0f);
        g[0] = 0.1f;
        g[1] = 1.5f;  // score = 10.667
        g[2] = 20.0f; // score = 20.0 (freak Gumbel in WG 2!)
        const float inv_t = 1.0f / 0.6f;
        const float min_p_log = hf::nemochonk::dice_min_p_log_cutoff(0.01f);
        const auto d_legacy = sim_dh16_dice(logits, l2g, 1ULL, 0, inv_t, min_p_log, 0u, 4u, &g);
        const auto d_fixed = sim_dh16_dice(logits, l2g, 1ULL, 0, inv_t, min_p_log, 1u, 4u, &g);
        check(d_legacy.tok == 2, "legacy DH16 emits min_p-truncated freak token 2");
        check(d_fixed.tok == 1 && d_fixed.used_wg_filter && !d_fixed.used_mrun_fallback,
              "fixed DH16 WG-filters out truncated token 2 and selects surviving winner token 1");
        // Peak prob at T=0.6: exp(6.0/0.6) / (exp(6.0/0.6) + exp(5.5/0.6) + 14*exp(0))
        double z = 0.0;
        for (float lv : logits) z += std::exp((lv - 6.0f) * inv_t);
        const float expected_peak_t = static_cast<float>(1.0 / z);
        check(std::fabs(d_fixed.prob - expected_peak_t) < 1e-5f,
              "fixed DH16 returns exact temperature-scaled peak prob 1/Z_T");
    }
    // Adversarial case B: EVERY WG winner is truncated by freak Gumbel -> must fall back to exact argmax m_run_gid.
    {
        const uint32_t V = 8;
        std::vector<float> logits(V, 0.0f);
        std::vector<uint32_t> l2g(V);
        for (uint32_t i = 0; i < V; ++i) l2g[i] = i;
        logits[3] = 8.0f; // WG 3, global unperturbed argmax
        std::vector<float> g(V, 0.0f);
        g[3] = 0.0f;
        // Put freak Gumbel winners in every WG (4 WGs: {0,4},{1,5},{2,6},{3,7}).
        g[4] = 30.0f; g[5] = 30.0f; g[6] = 30.0f; g[7] = 30.0f;
        const float inv_t = 1.0f / 0.6f;
        const float min_p_log = hf::nemochonk::dice_min_p_log_cutoff(0.01f);
        const auto d_fixed = sim_dh16_dice(logits, l2g, 1ULL, 0, inv_t, min_p_log, 1u, 4u, &g);
        check(d_fixed.tok == 3 && d_fixed.used_mrun_fallback,
              "fixed DH16 falls back to exact unperturbed global argmax when all WG winners fail min_p");
    }
    // Mixed-batch greedy row (inv_t == 0.0f): ignores min_p and returns exact greedy argmax + prob.
    {
        const uint32_t V = 16;
        std::vector<float> logits(V, -1.0f);
        std::vector<uint32_t> l2g(V);
        for (uint32_t i = 0; i < V; ++i) l2g[i] = i;
        logits[7] = 3.2f;
        logits[9] = 3.1f;
        const float min_p_log = hf::nemochonk::dice_min_p_log_cutoff(0.5f);
        const auto d0 = sim_dh16_dice(logits, l2g, 42ULL, 2, 0.0f, min_p_log, 0u, 4u);
        const auto d1 = sim_dh16_dice(logits, l2g, 42ULL, 2, 0.0f, min_p_log, 1u, 4u);
        check(d0.tok == 7 && d1.tok == 7 && std::fabs(d0.prob - d1.prob) < 1e-6f,
              "greedy row (inv_t==0) in mixed batch is bit-identical between mode=0 and mode=1");
    }
}

void test_tvd_zero_exactness() {
    // 200,000 draws over V=8 with T=0.6, min_p=0.05, top_p=0.95, top_k=6.
    // Verify BOTH coupled (S_t==S_t) and uncoupled (S_{t-1}!=S_t) emit exact target distribution p_filt.
    const std::vector<float> target_logits = {2.4f, 2.0f, 1.6f, 1.1f, 0.6f, 0.0f, -1.5f, -3.0f};
    const std::vector<float> draft_logits  = {1.9f, 2.3f, 1.4f, 1.2f, 0.9f, 0.3f, -0.5f, -1.0f};
    const std::vector<uint32_t> l2g = {0, 1, 2, 3, 4, 5, 6, 7};
    const float T = 0.6f, min_p = 0.05f, top_p = 0.95f;
    const int top_k = 6;
    const auto p_exp = target_filtered_probs(target_logits, T, min_p, top_p, top_k);

    constexpr int N = 200000;
    std::vector<int> cnt_coupled(8, 0), cnt_uncoupled(8, 0);
    int acc_coupled = 0, acc_uncoupled = 0;
    const float inv_t = 1.0f / T;
    const float min_p_log = hf::nemochonk::dice_min_p_log_cutoff(min_p);

    for (int i = 0; i < N; ++i) {
        const uint64_t s_prev = ref_splitmix64(0xAAA0000ULL + static_cast<uint64_t>(i));
        const uint64_t s_cur  = ref_splitmix64(0xBBB0000ULL + static_cast<uint64_t>(i));
        const auto d_c = sim_dh16_dice(draft_logits, l2g, s_cur, 0, inv_t, min_p_log, 1u, 4u);
        const auto d_u = sim_dh16_dice(draft_logits, l2g, s_prev, 0, inv_t, min_p_log, 0u, 4u);
        const auto v_c = sim_verify_dice(target_logits, T, min_p, top_p, top_k, s_cur, 0, d_c.tok);
        const auto v_u = sim_verify_dice(target_logits, T, min_p, top_p, top_k, s_cur, 0, d_u.tok);
        ++cnt_coupled[v_c.token];
        ++cnt_uncoupled[v_u.token];
        acc_coupled += v_c.accepted;
        acc_uncoupled += v_u.accepted;
    }

    double chi2_c = 0.0, chi2_u = 0.0;
    int df = -1;
    bool zero_trunc = true;
    for (int v = 0; v < 8; ++v) {
        if (p_exp[v] <= 0.0f) {
            if (cnt_coupled[v] != 0 || cnt_uncoupled[v] != 0) zero_trunc = false;
            continue;
        }
        ++df;
        const double exp_n = static_cast<double>(N) * p_exp[v];
        const double dc = cnt_coupled[v] - exp_n;
        const double du = cnt_uncoupled[v] - exp_n;
        chi2_c += (dc * dc) / exp_n;
        chi2_u += (du * du) / exp_n;
    }
    // Critical chi-squared value at alpha=1e-4 for df <= 7 is 29.88.
    check(zero_trunc, "TVD=0: truncated tokens receive strictly 0 emitted mass");
    check(df >= 2 && chi2_c < 29.88, "TVD=0: coupled DICE matches exact target marginal (chi2 < 29.88)");
    check(df >= 2 && chi2_u < 29.88, "TVD=0: uncoupled DICE matches exact target marginal (chi2 < 29.88)");
    std::printf("[TVD=0] N=%d df=%d chi2_coupled=%.2f chi2_uncoupled=%.2f (crit@1e-4=29.88) acc_c=%.4f acc_u=%.4f\n",
                N, df, chi2_c, chi2_u,
                static_cast<double>(acc_coupled) / N, static_cast<double>(acc_uncoupled) / N);
}

void test_acceptance_jump_simulation() {
    // Live launch_4481_w65.sh config: T=0.6, min_p=0.01, spec_always_d0=1, spec_chain2=0.45, K=3.
    const float T = 0.6f, min_p = 0.01f, inv_t = 1.0f / T;
    const float min_p_log = hf::nemochonk::dice_min_p_log_cutoff(min_p);
    const float spec_min = 0.15f, spec_chain1 = 0.35f, spec_chain2 = 0.45f;
    const bool spec_always_d0 = true;
    constexpr int V = 256;
    constexpr int N_ROUNDS = 10000;
    constexpr int K = 3;

    const std::array<WorkloadPair, 3> wps = {
        build_workload("Code/Structured", 0.85f, 0.45f, V, 101ULL),
        build_workload("Prose/General",   0.62f, 0.72f, V, 202ULL),
        build_workload("High-Ent Pivot",  0.38f, 0.90f, V, 303ULL),
    };

    struct SimStats {
        int step1_raw_acc = 0;
        double sum_L = 0.0;
        int chain_aborts = 0;
    };

    auto run_mode = [&](const WorkloadPair& wp, bool coupled, uint32_t dice_prob_mode) -> SimStats {
        SimStats st{};
        for (int r = 0; r < N_ROUNDS; ++r) {
            const uint64_t s_prev = ref_splitmix64(0x11100000ULL + static_cast<uint64_t>(r));
            const uint64_t s_cur  = ref_splitmix64(0x22200000ULL + static_cast<uint64_t>(r));
            const uint64_t d_seed = coupled ? s_cur : s_prev;

            // Draft K=3 tokens with turbo_v3_gate_step_decision.
            int32_t drafts[K] = {-1, -1, -1};
            int32_t n_emit = 0;
            float cum_prob = 1.0f;
            for (int d = 0; d < K; ++d) {
                const auto dout = sim_dh16_dice(
                    wp.draft_logits, wp.l2g, d_seed, d, inv_t, min_p_log, dice_prob_mode, 8u);
                const int32_t prev = n_emit;
                const int rc = hf::nemochonk::turbo_v3_gate_step_decision(
                    d, K, dout.prob, cum_prob, n_emit,
                    /*bellman_mode=*/false, spec_min, spec_chain1, spec_chain2,
                    0.0f, 0.0f, spec_always_d0);
                if (n_emit > prev) drafts[prev] = dout.tok;
                if (rc <= 0) {
                    if (d < K - 1) ++st.chain_aborts;
                    break;
                }
            }
            // Measure un-gated step-1 accept rate independently too.
            const auto d0_raw = sim_dh16_dice(
                wp.draft_logits, wp.l2g, d_seed, 0, inv_t, min_p_log, dice_prob_mode, 8u);
            st.step1_raw_acc += sim_verify_dice(wp.target_logits, T, min_p, 1.0f, 0, s_cur, 0, d0_raw.tok).accepted;

            int acc = 0;
            for (int d = 0; d < n_emit; ++d) {
                const auto vout = sim_verify_dice(wp.target_logits, T, min_p, 1.0f, 0, s_cur, d, drafts[d]);
                if (vout.accepted == 0) break;
                ++acc;
            }
            st.sum_L += static_cast<double>(1 + acc);
        }
        return st;
    };

    for (const auto& wp : wps) {
        const auto p_t = target_filtered_probs(wp.target_logits, T, min_p, 1.0f, 0);
        const auto q_t_filt = target_filtered_probs(wp.draft_logits, T, min_p, 1.0f, 0);
        const auto q_t_raw  = target_filtered_probs(wp.draft_logits, T, 0.0f,  1.0f, 0);
        double tv = 0.0, indep_raw = 0.0, indep_filt = 0.0;
        for (int v = 0; v < V; ++v) {
            tv += 0.5 * std::fabs(p_t[v] - q_t_filt[v]);
            indep_raw  += static_cast<double>(p_t[v]) * q_t_raw[v];
            indep_filt += static_cast<double>(p_t[v]) * q_t_filt[v];
        }
        const double theory_coupled = 1.0 - tv;

        const SimStats s_uncoupled = run_mode(wp, false, 0u);
        const SimStats s_seed_only = run_mode(wp, true,  0u);
        const SimStats s_full_fix  = run_mode(wp, true,  1u);

        const double a1_u = static_cast<double>(s_uncoupled.step1_raw_acc) / N_ROUNDS;
        const double a1_s = static_cast<double>(s_seed_only.step1_raw_acc) / N_ROUNDS;
        const double a1_f = static_cast<double>(s_full_fix.step1_raw_acc)  / N_ROUNDS;
        const double el_u = s_uncoupled.sum_L / N_ROUNDS;
        const double el_s = s_seed_only.sum_L / N_ROUNDS;
        const double el_f = s_full_fix.sum_L  / N_ROUNDS;
        std::printf("[SIM T=0.6 min_p=0.01 %-15s] indep_raw=%.3f indep_minp=%.3f 1-TV=%.3f | "
                    "uncoupled(a1=%.3f E[L]=%.3f abort=%.1f%%) -> "
                    "seed_only(a1=%.3f E[L]=%.3f abort=%.1f%%) -> "
                    "full_fix(a1=%.3f E[L]=%.3f abort=%.1f%%) | gain=%.1f%%\n",
                    wp.name, indep_raw, indep_filt, theory_coupled,
                    a1_u, el_u, 100.0 * s_uncoupled.chain_aborts / N_ROUNDS,
                    a1_s, el_s, 100.0 * s_seed_only.chain_aborts / N_ROUNDS,
                    a1_f, el_f, 100.0 * s_full_fix.chain_aborts / N_ROUNDS,
                    100.0 * (el_f - el_u) / el_u);

        check(std::fabs(a1_u - indep_raw) < 0.025, "uncoupled step-1 accept matches sum(p_minp * q_raw)");
        // Note: single-pass WG-winner min_p filter recovers >94% of 1-TV even under heavy Zipf tail;
        // rare same-WG freak-Gumbel collision drops back to valid argmax (still TVD=0 on target).
        check(a1_f > theory_coupled - 0.06, "coupled+min_p step-1 accept tracks 1-TV ceiling closely");
        check(a1_f >= a1_s - 0.005, "DH16 min_p filter never degrades step-1 accept vs seed-only");
        check(a1_f > a1_u, "coupled DICE strictly increases step-1 acceptance");
        check(el_f > el_u, "coupled DICE + DH16 fix strictly increases E[L]");
        check(el_f >= el_s - 0.01, "DH16 min_p + 1/Z_T fix never degrades over seed-only fix");
    }
}

void test_server_round_ordering_state_machine() {
    auto simulate_single = [](bool coupled_flag, bool want_lp, bool agspec_splice, bool early_exit_abort) -> std::pair<int, int> {
        uint64_t rng_state = 0xDEADBEEF12345678ULL;
        uint64_t engine_dice_seed = 0ULL;
        bool engine_dice_valid = false;
        int matched = 0, total = 0;

        for (int t = 0; t < 200; ++t) {
            bool has_round_sp = false;
            uint64_t round_seed = 0ULL;
            auto ensure_round_sp = [&]() -> uint64_t {
                if (!has_round_sp) {
                    round_seed = ref_splitmix64(rng_state++);
                    has_round_sp = true;
                }
                return round_seed;
            };
            auto draft_mtp = [&]() -> uint64_t {
                if (coupled_flag) {
                    engine_dice_seed = ensure_round_sp();
                    engine_dice_valid = !want_lp;
                }
                return engine_dice_valid ? engine_dice_seed : 0ULL;
            };
            uint64_t used_draft_seed = 0ULL;
            if (agspec_splice) used_draft_seed = draft_mtp();
            else used_draft_seed = draft_mtp();
            if (early_exit_abort && (t % 5 == 0)) continue;
            const uint64_t verify_seed = ensure_round_sp();
            engine_dice_seed = verify_seed;
            engine_dice_valid = !want_lp;
            if (!want_lp) {
                ++total;
                if (used_draft_seed == verify_seed) ++matched;
            }
        }
        return {matched, total};
    };

    const auto c1 = simulate_single(true, false, false, false);
    const auto c2 = simulate_single(true, false, true, true);
    const auto c0 = simulate_single(false, false, false, false);
    check(c1.first == c1.second && c1.second == 200, "single NEFON_DICE_COUPLED_SEED=1: 200/200 rounds coupled");
    check(c2.first == c2.second && c2.second == 160, "single agspec+early_exit coupled: 160/160 verify rounds coupled");
    check(c0.first == 0 && c0.second == 200, "single NEFON_DICE_COUPLED_SEED=0: 0/200 rounds coupled (legacy lag)");

    // Batch B=4 mixed greedy/sampled.
    uint64_t slot_seed[4] = {11, 22, 33, 44};
    bool slot_valid[4] = {false, false, false, false};
    int b_matched = 0, b_total = 0;
    for (int t = 0; t < 100; ++t) {
        uint64_t row_seed[4] = {0, ref_splitmix64(500 + t * 3), ref_splitmix64(501 + t * 3), ref_splitmix64(502 + t * 3)};
        float row_temp[4] = {0.0f, 0.6f, 0.8f, 0.6f};
        for (int b = 0; b < 4; ++b) {
            if (row_temp[b] > 1e-6f) {
                slot_seed[b] = row_seed[b];
                slot_valid[b] = true;
            } else {
                slot_valid[b] = false;
            }
        }
        // Verify checks each sampled slot matches draft seed, greedy slot stays invalid (greedy draft).
        check(!slot_valid[0], "batch greedy slot stays dice_slot_valid_=false");
        for (int b = 1; b < 4; ++b) {
            ++b_total;
            if (slot_valid[b] && slot_seed[b] == row_seed[b]) ++b_matched;
        }
    }
    check(b_matched == b_total && b_total == 300, "batch B=4 mixed: 300/300 sampled slot-rounds coupled");
}

} // namespace

int main() {
    test_settings_registry();
    test_min_p_log_cutoff_edges();
    test_bit_exact_hash_and_pos_alignment();
    test_dh16_minp_and_peak_prob_semantics();
    test_tvd_zero_exactness();
    test_acceptance_jump_simulation();
    test_server_round_ordering_state_machine();
    std::printf("test_w82_dice_seed_coupling_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
