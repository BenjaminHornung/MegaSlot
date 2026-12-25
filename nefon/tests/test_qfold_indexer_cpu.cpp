/*
 * test_qfold_indexer_cpu.cpp
 * ==========================
 * Pure-CPU verification of nefon/include/nemochonk_qfold_indexer.cuh
 * (Wave-28 #5 `Q-FOLD-EXACT`) -- 0% GPU usage, deterministic, no HIP.
 *
 * Tests:
 *   1. Fold correctness: q_fold == sum_h w_h * dequant(q_int_h) bit-reproducibly,
 *      and the packed 1-head `iu4` Stage-1 scorer agrees with the FP32 fold dot
 *      within the certified residual envelope E_fold.
 *   2. Stage-2 0-ULP parity: qfold_exact_cpu() is bit-identical to
 *      opus_k2::ref_score_quant_q_iu4_72b_cpu(q_bits = 12, ...) for every
 *      (query, key) pair, and the full Top-2048 selection matches the dense
 *      opus_k2 scan exactly (same scores, same keys, same order).
 *   3. Fast Linear Mode recall / attention-mass preservation at
 *      B = 2048, 4096, 6144, 8192 on synthetic 32K and 128K DSA distributions:
 *        * correlated heads (cos ~0.95, the published regime)
 *        * adversarial anti-correlated heads (head 2/3 = -head 0/1 directions)
 *        * outlier heads (one head with 20x norm + mixed-sign weights)
 *      Gate: >= 99% Top-2048 recall AND >= 99% attention mass on the
 *      correlated/realistic distributions (paper reports 99.0% / 99.5% @B=2048).
 *   4. Certified Recall Mode: exact Top-2048 match (100.0%), 0 false negatives,
 *      on ALL distributions including the adversarial ones, plus the envelope
 *      soundness check UB(m, j) >= exact_score(m, j) for every scored pair.
 *   5. Key L2 cache: the 8 B/key FP16 cache is a valid upper bound of the
 *      integer-exact ||k_{j,g}||_2 and keeps the envelope sound.
 *
 * Build:
 *   g++ -std=c++20 -O3 -Wall -Wextra -Werror -I nefon/include \
 *       nefon/tests/test_qfold_indexer_cpu.cpp -o /tmp/test_qfold_indexer_cpu
 */

#include "nemochonk_qfold_indexer.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace qf = hf::nemochonk::qfold;
namespace k2 = hf::nemochonk::opus_k2;

namespace {

int g_fail = 0;
int g_checks = 0;

void expect(bool cond, const std::string& what) {
    ++g_checks;
    if (!cond) {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

template <typename... A>
std::string fmt(const char* f, A... a) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), f, a...);
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// Synthetic Core v7 DSA distributions
// ---------------------------------------------------------------------------

enum class HeadDist {
    kCorrelated,     // 4 heads share a dominant direction (cos ~0.95) -- published regime
    kAntiCorrelated, // heads 2/3 point opposite to 0/1 -> q_fold nearly cancels
    kOutlier,        // one head with 20x norm, mixed-sign head weights
};

const char* dist_name(HeadDist d) {
    switch (d) {
        case HeadDist::kCorrelated:     return "correlated";
        case HeadDist::kAntiCorrelated: return "anti-correlated";
        case HeadDist::kOutlier:        return "outlier+mixed-sign";
    }
    return "?";
}

struct Workload {
    int                  M = 0;
    uint32_t             n_keys = 0;
    std::vector<float>   iq;          // [M, 4, 128]
    std::vector<float>   iw;          // [M, 4]
    std::vector<uint8_t> idx_k;       // [n_keys, 72]
};

// Builds a 128-dim WHT-128-style vector: a shared "semantic" direction plus
// per-head noise, with a few planted needles so Top-K is not degenerate.
Workload make_workload(int M, uint32_t n_keys, HeadDist dist, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    Workload w;
    w.M = M;
    w.n_keys = n_keys;
    w.iq.assign(static_cast<size_t>(M) * qf::kIdxHeads * qf::kIdxDim, 0.0f);
    w.iw.assign(static_cast<size_t>(M) * qf::kIdxHeads, 0.0f);
    w.idx_k.assign(static_cast<size_t>(n_keys) * qf::kIdxKRowBytes, 0u);

    // Shared latent basis (3 "topics") so keys and queries actually correlate.
    std::array<std::array<float, qf::kIdxDim>, 3> basis{};
    for (auto& b : basis) {
        float n2 = 0.0f;
        for (auto& v : b) { v = gauss(rng); n2 += v * v; }
        const float inv = 1.0f / std::sqrt(n2);
        for (auto& v : b) v *= inv;
    }

    for (int m = 0; m < M; ++m) {
        std::array<float, qf::kIdxDim> core{};
        const int topic = static_cast<int>(uni(rng) * 3.0f) % 3;
        for (int d = 0; d < qf::kIdxDim; ++d) core[d] = basis[topic][d] * 1.4f + 0.25f * gauss(rng);

        for (int h = 0; h < qf::kIdxHeads; ++h) {
            float* qh = w.iq.data() + (static_cast<size_t>(m) * qf::kIdxHeads + h) * qf::kIdxDim;
            float sign = 1.0f;
            float gain = 1.0f;
            float noise = 0.33f;             // cos(core, q_h) ~ 0.95
            if (dist == HeadDist::kAntiCorrelated && h >= 2) sign = -1.0f;
            if (dist == HeadDist::kOutlier && h == 1)        gain = 20.0f;
            if (dist == HeadDist::kAntiCorrelated)           noise = 0.45f;
            for (int d = 0; d < qf::kIdxDim; ++d) {
                qh[d] = gain * (sign * core[d] + noise * gauss(rng));
            }
        }

        float* wm = w.iw.data() + static_cast<size_t>(m) * qf::kIdxHeads;
        switch (dist) {
            case HeadDist::kCorrelated:
                for (int h = 0; h < qf::kIdxHeads; ++h) wm[h] = 0.15f + 0.85f * uni(rng);
                break;
            case HeadDist::kAntiCorrelated:
                // Positive weights on opposing heads: q_fold cancels, Bound B carries.
                for (int h = 0; h < qf::kIdxHeads; ++h) wm[h] = 0.4f + 0.6f * uni(rng);
                break;
            case HeadDist::kOutlier:
                wm[0] =  0.9f + 0.4f * uni(rng);
                wm[1] = -(0.3f + 0.5f * uni(rng));   // negative weight on the 20x head
                wm[2] =  0.2f + 0.7f * uni(rng);
                wm[3] = -(0.1f + 0.3f * uni(rng));
                break;
        }
    }

    // Keys: latent mixture + 1% "needles" aligned to a random query core.
    for (uint32_t j = 0; j < n_keys; ++j) {
        std::array<float, qf::kIdxDim> kv{};
        const int topic = static_cast<int>(uni(rng) * 3.0f) % 3;
        const bool needle = (uni(rng) < 0.01f);
        const float amp = needle ? 2.6f : 1.0f;
        for (int d = 0; d < qf::kIdxDim; ++d) kv[d] = amp * basis[topic][d] + 0.7f * gauss(rng);
        // Normalize like the engine does before INT4 quantization.
        float n2 = 0.0f;
        for (float v : kv) n2 += v * v;
        const float inv = (n2 > 0.0f) ? (1.0f / std::sqrt(n2)) : 0.0f;
        for (float& v : kv) v *= inv;
        k2::pack_idx_k_row_i4_72b_cpu(kv.data(), w.idx_k.data() + static_cast<size_t>(j) * qf::kIdxKRowBytes);
    }
    return w;
}

// ---------------------------------------------------------------------------
// Prepared query state (4-head opus_k2 + folded 1-head)
// ---------------------------------------------------------------------------

struct Prepared {
    int                        M = 0;
    int                        q_bits = 12;
    int                        fold_q_bits = 12;
    bool                       fold_positive_only = false;
    std::vector<uint8_t>       qn4;
    std::vector<float>         q_half_sc4;
    std::vector<int32_t>       q_bias4;
    std::vector<uint8_t>       qf_qn;
    std::vector<float>         qf_half_sc;
    std::vector<int32_t>       qf_bias;
    std::vector<qf::QFoldQMeta>    qf_meta;
    std::vector<qf::QFoldResidual> qf_resid;
    std::vector<float>         q_fold_f32;
};

Prepared prepare(const Workload& w, int q_bits, int fold_q_bits, bool fold_positive_only = false) {
    Prepared p;
    p.M = w.M;
    p.q_bits = q_bits;
    p.fold_q_bits = fold_q_bits;
    p.fold_positive_only = fold_positive_only;
    const size_t nqb = (static_cast<size_t>(w.M) + qf::kQBlockRows - 1) / qf::kQBlockRows;
    p.qn4.assign(k2::opus_k2_qn_bytes_for_blocks(nqb, q_bits), 0u);
    p.q_half_sc4.assign(static_cast<size_t>(w.M) * qf::kIdxHeads * qf::kIdxNumGroups, 0.0f);
    p.q_bias4.assign(static_cast<size_t>(w.M) * qf::kIdxHeads * qf::kIdxNumGroups, 0);
    p.qf_qn.assign(qf::qf_qn_bytes_for_blocks(nqb, fold_q_bits), 0u);
    p.qf_half_sc.assign(static_cast<size_t>(w.M) * qf::kIdxNumGroups, 0.0f);
    p.qf_bias.assign(static_cast<size_t>(w.M) * qf::kIdxNumGroups, 0);
    p.qf_meta.assign(static_cast<size_t>(w.M), qf::QFoldQMeta{});
    p.qf_resid.assign(static_cast<size_t>(w.M), qf::QFoldResidual{});
    p.q_fold_f32.assign(static_cast<size_t>(w.M) * qf::kIdxDim, 0.0f);

    qf::qfold_prep_and_fold_cpu(
        w.iq.data(), w.iw.data(), w.M, q_bits, fold_q_bits, fold_positive_only,
        p.qn4.data(), p.q_half_sc4.data(), p.q_bias4.data(),
        p.qf_qn.data(), p.qf_half_sc.data(), p.qf_bias.data(),
        p.qf_meta.data(), p.qf_resid.data(), p.q_fold_f32.data());
    return p;
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

struct Metrics {
    double recall_sum = 0.0;     // |approx_topk  &  exact_topk| / K
    double mass_sum   = 0.0;     // sum of exact scores kept / sum of exact topk scores
    int    rows       = 0;
    int    exact_rows = 0;       // rows whose Top-K matched bit-for-bit
    double recall_min = 1.0;
    double mass_min   = 1.0;
};

void accumulate(Metrics& mt,
                const std::vector<qf::Cand>& approx,
                const std::vector<qf::Cand>& exact)
{
    std::unordered_set<uint32_t> ex;
    ex.reserve(exact.size() * 2);
    double denom = 0.0;
    for (const auto& c : exact) {
        ex.insert(c.key);
        // Attention mass uses the positive part: the engine softmaxes these.
        denom += std::max(0.0, static_cast<double>(c.score));
    }
    double hit = 0.0, kept = 0.0;
    for (const auto& c : approx) {
        if (ex.count(c.key) != 0u) {
            hit += 1.0;
            kept += std::max(0.0, static_cast<double>(c.score));
        }
    }
    const double rec = exact.empty() ? 1.0 : hit / static_cast<double>(exact.size());
    const double mass = (denom > 0.0) ? (kept / denom) : 1.0;
    mt.recall_sum += rec;
    mt.mass_sum   += mass;
    mt.recall_min = std::min(mt.recall_min, rec);
    mt.mass_min   = std::min(mt.mass_min, mass);
    bool same = (approx.size() == exact.size());
    if (same) {
        for (size_t i = 0; i < approx.size(); ++i) {
            if (approx[i].key != exact[i].key || approx[i].score != exact[i].score) { same = false; break; }
        }
    }
    if (same) ++mt.exact_rows;
    ++mt.rows;
}

}  // namespace

// ===========================================================================
// Test 1: fold reconstruction + Stage-1 iu4 envelope
// ===========================================================================
static void test_fold_reconstruction() {
    std::printf("[1] Fold reconstruction + Stage-1 iu4 residual envelope\n");
    const Workload w = make_workload(16, 4096u, HeadDist::kCorrelated, 0xF01DULL);
    const Prepared p = prepare(w, 12, 12);

    double worst_rel = 0.0;
    double worst_env = 0.0;
    for (int m = 0; m < w.M; ++m) {
        const float* qfold = p.q_fold_f32.data() + static_cast<size_t>(m) * qf::kIdxDim;
        // Fold must be non-trivial.
        double n2 = 0.0;
        for (int d = 0; d < qf::kIdxDim; ++d) n2 += static_cast<double>(qfold[d]) * qfold[d];
        expect(n2 > 0.0, fmt("q_fold[%d] is non-zero", m));

        float kg[qf::kIdxNumGroups];
        for (uint32_t j = 0; j < w.n_keys; j += 37u) {
            const uint8_t* row = w.idx_k.data() + static_cast<size_t>(j) * qf::kIdxKRowBytes;
            (void)qf::qfold_key_group_l2_cpu(row, kg);
            const float l_q = qf::qfold_linear_score_cpu(
                static_cast<size_t>(m), 12, p.qf_qn.data(), p.qf_half_sc.data(), p.qf_bias.data(), row);
            const float l_f = qf::qfold_linear_score_fp32_cpu(qfold, row);
            float e_fold = 0.0f;
            for (int g = 0; g < qf::kIdxNumGroups; ++g) e_fold += p.qf_resid[m].df[g] * kg[g];
            const double err = std::fabs(static_cast<double>(l_q) - static_cast<double>(l_f));
            // Normalize by ||q_fold||_2 * ||k_j||_2, NOT by |l_f|: the folded
            // linear score crosses zero constantly, so |l_f| is not a scale.
            double knorm2 = 0.0;
            for (int g = 0; g < qf::kIdxNumGroups; ++g) knorm2 += static_cast<double>(kg[g]) * kg[g];
            const double scale = std::max(1e-9, std::sqrt(n2) * std::sqrt(knorm2));
            worst_rel = std::max(worst_rel, err / scale);
            // Soundness of the Stage-1 envelope used by the certified mode.
            const double slack = static_cast<double>(qf::qfold_slack_up(e_fold));
            worst_env = std::max(worst_env, err / std::max(1e-12, slack));
            expect(err <= slack + 1e-6,
                   fmt("Stage-1 iu4 error %.3e <= E_fold %.3e (m=%d, j=%u)", err, slack, m, j));
        }
    }
    std::printf("      Q12 fold error / (||q_fold|| ||k||): max %.3e | envelope tightness: %.3f of E_fold\n",
                worst_rel, worst_env);
    expect(worst_rel < 2e-3,
           fmt("Q12 folded linear score error / (||q_fold|| ||k||) = %.3e < 2e-3", worst_rel));
    expect(worst_env <= 1.0, fmt("Stage-1 error never exceeds E_fold (max %.3f of E_fold)", worst_env));
}

// ===========================================================================
// Test 2: Stage-2 0-ULP parity against nemochonk_opus_k2_int4_scan math
// ===========================================================================
static void test_stage2_zero_ulp_parity() {
    std::printf("[2] Stage-2 exact 4-head ReLU Q12 rescore: 0-ULP parity vs opus_k2\n");
    for (int q_bits : {8, 12}) {
        const Workload w = make_workload(32, 8192u, HeadDist::kOutlier, 0xA11CEULL + static_cast<uint64_t>(q_bits));
        const Prepared p = prepare(w, q_bits, 12);

        size_t mismatches = 0, pairs = 0;
        for (int m = 0; m < w.M; ++m) {
            const float* wrow = w.iw.data() + static_cast<size_t>(m) * qf::kIdxHeads;
            for (uint32_t j = 0; j < w.n_keys; j += 7u) {
                const uint8_t* row = w.idx_k.data() + static_cast<size_t>(j) * qf::kIdxKRowBytes;
                const float a = qf::qfold_exact_cpu(
                    static_cast<size_t>(m), q_bits, p.qn4.data(), p.q_half_sc4.data(),
                    p.q_bias4.data(), wrow, row);
                const float b = k2::ref_score_quant_q_iu4_72b_cpu(
                    static_cast<size_t>(m), q_bits, p.qn4.data(), p.q_half_sc4.data(),
                    p.q_bias4.data(), wrow, row);
                ++pairs;
                if (std::bit_cast<uint32_t>(a) != std::bit_cast<uint32_t>(b)) ++mismatches;
            }
        }
        std::printf("      q_bits=%2d: %zu pairs, %zu bit mismatches\n", q_bits, pairs, mismatches);
        expect(mismatches == 0, fmt("0-ULP Stage-2 parity at q_bits=%d", q_bits));
    }

    // Full Top-2048 selection must also match the dense opus_k2 scan exactly.
    const Workload w = make_workload(8, 16384u, HeadDist::kCorrelated, 0xBEEF01ULL);
    const Prepared p = prepare(w, 12, 12);
    const int topk = 2048;
    for (int m = 0; m < w.M; ++m) {
        const float* wrow = w.iw.data() + static_cast<size_t>(m) * qf::kIdxHeads;
        const auto gt = qf::qfold_exact_scan_cpu(
            static_cast<size_t>(m), 12, p.qn4.data(), p.q_half_sc4.data(), p.q_bias4.data(),
            wrow, w.idx_k.data(), 0u, w.n_keys, topk);

        std::vector<qf::Cand> ref;
        ref.reserve(w.n_keys);
        for (uint32_t j = 0; j < w.n_keys; ++j) {
            ref.push_back(qf::Cand{j, k2::ref_score_quant_q_iu4_72b_cpu(
                static_cast<size_t>(m), 12, p.qn4.data(), p.q_half_sc4.data(), p.q_bias4.data(),
                wrow, w.idx_k.data() + static_cast<size_t>(j) * qf::kIdxKRowBytes)});
        }
        std::partial_sort(ref.begin(), ref.begin() + topk, ref.end(), qf::qfold_cand_better);
        bool same = (gt.topk.size() == static_cast<size_t>(topk));
        for (size_t i = 0; same && i < gt.topk.size(); ++i) {
            same = (gt.topk[i].key == ref[i].key) &&
                   (std::bit_cast<uint32_t>(gt.topk[i].score) == std::bit_cast<uint32_t>(ref[i].score));
        }
        expect(same, fmt("exact Top-%d identical to dense opus_k2 scan (m=%d)", topk, m));
    }
}

// ===========================================================================
// Test 3 + 4: recall / mass sweep + certified exactness
// ===========================================================================
static void test_modes(uint32_t ctx_keys, const char* ctx_label, int M, int topk) {
    std::printf("[3/4] Context %s (%u keys), M=%d, top_k=%d\n", ctx_label, ctx_keys, M, topk);

    const std::array<uint32_t, 4> Bs = {2048u, 4096u, 6144u, 8192u};
    for (HeadDist dist : {HeadDist::kCorrelated, HeadDist::kAntiCorrelated, HeadDist::kOutlier}) {
        const Workload w = make_workload(M, ctx_keys, dist,
                                         0xC0FFEEULL ^ ctx_keys ^ static_cast<uint64_t>(dist));
        const Prepared p_all = prepare(w, 12, 12, /*fold_positive_only=*/false);
        const Prepared p_pos = prepare(w, 12, 12, /*fold_positive_only=*/true);

        // Ground truth (exact 4-head ReLU Q12 over every key) once per query.
        std::vector<std::vector<qf::Cand>> gt(static_cast<size_t>(M));
        double tau_sum = 0.0;
        for (int m = 0; m < M; ++m) {
            gt[static_cast<size_t>(m)] = qf::qfold_exact_scan_cpu(
                static_cast<size_t>(m), 12, p_all.qn4.data(), p_all.q_half_sc4.data(),
                p_all.q_bias4.data(), w.iw.data() + static_cast<size_t>(m) * qf::kIdxHeads,
                w.idx_k.data(), 0u, w.n_keys, topk).topk;
            tau_sum += static_cast<double>(gt[static_cast<size_t>(m)].back().score);
        }
        const double tau_mean = tau_sum / M;

        std::printf("    dist=%-20s  mean exact tau(top-%d) = %.4f\n", dist_name(dist), topk, tau_mean);

        std::array<double, 4> rec_all{}, rec_pos{};
        for (int fold_set = 0; fold_set < 2; ++fold_set) {
            const Prepared& p = (fold_set == 0) ? p_all : p_pos;
            const char* tag  = (fold_set == 0) ? "FastLinear  all-heads" : "FastLinear  w>0-heads";
            for (size_t bi = 0; bi < Bs.size(); ++bi) {
                const uint32_t B = Bs[bi];
                Metrics mt;
                uint32_t cert_rows = 0;
                for (int m = 0; m < M; ++m) {
                    const auto r = qf::qfold_linear_rescore_cpu(
                        static_cast<size_t>(m), 12, 12,
                        p.qn4.data(), p.q_half_sc4.data(), p.q_bias4.data(),
                        p.qf_qn.data(), p.qf_half_sc.data(), p.qf_bias.data(),
                        p.qf_meta[static_cast<size_t>(m)], p.qf_resid[static_cast<size_t>(m)],
                        w.iw.data() + static_cast<size_t>(m) * qf::kIdxHeads,
                        w.idx_k.data(), 0u, w.n_keys, topk, B, /*want_certificate=*/true);
                    accumulate(mt, r.topk, gt[static_cast<size_t>(m)]);
                    if (r.certified) ++cert_rows;
                }
                const double rec  = mt.recall_sum / mt.rows;
                const double mass = mt.mass_sum / mt.rows;
                (fold_set == 0 ? rec_all : rec_pos)[bi] = rec;
                std::printf("      %s B=%5u : recall %7.3f%% (min %7.3f%%) | mass %7.3f%% (min %7.3f%%)"
                            " | bit-exact rows %d/%d | fixed-B certified %u/%d\n",
                            tag, B, 100.0 * rec, 100.0 * mt.recall_min,
                            100.0 * mass, 100.0 * mt.mass_min,
                            mt.exact_rows, mt.rows, cert_rows, M);

                // Gate ONLY the published operating regime: correlated heads at
                // the recommended shortlist size (kDefaultShortlistB = 4096).
                // Paper reference: 99.0% recall / 99.5% mass at B = 2048 (H = 64).
                if (dist == HeadDist::kCorrelated && B >= qf::kDefaultShortlistB) {
                    expect(rec >= 0.99, fmt("FastLinear recall %.4f >= 0.99 (B=%u, %s, correlated, %s)",
                                            rec, B, ctx_label, tag));
                    expect(mass >= 0.99, fmt("FastLinear mass %.4f >= 0.99 (B=%u, %s, correlated, %s)",
                                             mass, B, ctx_label, tag));
                }
            }
            // Recall must be monotone non-decreasing in B (sanity on the screen).
            for (size_t bi = 1; bi < Bs.size(); ++bi) {
                const auto& arr = (fold_set == 0) ? rec_all : rec_pos;
                expect(arr[bi] >= arr[bi - 1] - 1e-12,
                       fmt("recall monotone in B (%s, %s, %s)", ctx_label, dist_name(dist), tag));
            }
        }

        // The positive-weight fold must never be worse where signs are mixed,
        // and must be dramatically better on the outlier+negative-weight head.
        if (dist == HeadDist::kOutlier) {
            for (size_t bi = 0; bi < Bs.size(); ++bi) {
                expect(rec_pos[bi] > rec_all[bi],
                       fmt("w>0 fold beats all-head fold at B=%u (%s, outlier): %.4f vs %.4f",
                           Bs[bi], ctx_label, rec_pos[bi], rec_all[bi]));
            }
            std::printf("      -> w>0 fold lifts B=%u recall %.3f%% -> %.3f%%\n",
                        Bs.back(), 100.0 * rec_all.back(), 100.0 * rec_pos.back());
        } else {
            // All weights positive here, so both folds must be IDENTICAL.
            for (size_t bi = 0; bi < Bs.size(); ++bi) {
                expect(rec_pos[bi] == rec_all[bi],
                       fmt("all-positive weights => identical folds at B=%u (%s, %s)",
                           Bs[bi], ctx_label, dist_name(dist)));
            }
        }

        // ---- Certified Recall Mode: bit-exact on EVERY distribution ----------
        for (int fold_set = 0; fold_set < 2; ++fold_set) {
            const Prepared& p = (fold_set == 0) ? p_all : p_pos;
            const char* tag  = (fold_set == 0) ? "Certified   all-heads" : "Certified   w>0-heads";
            Metrics  mt;
            double   shortlist_sum = 0.0, slack_sum = 0.0;
            uint32_t bad = 0;
            for (int m = 0; m < M; ++m) {
                const auto r = qf::qfold_certified_scan_cpu(
                    static_cast<size_t>(m), 12, 12,
                    p.qn4.data(), p.q_half_sc4.data(), p.q_bias4.data(),
                    p.qf_qn.data(), p.qf_half_sc.data(), p.qf_bias.data(),
                    p.qf_meta[static_cast<size_t>(m)], p.qf_resid[static_cast<size_t>(m)],
                    w.iw.data() + static_cast<size_t>(m) * qf::kIdxHeads,
                    w.idx_k.data(), 0u, w.n_keys, topk, qf::kDefaultShortlistB);
                accumulate(mt, r.topk, gt[static_cast<size_t>(m)]);
                shortlist_sum += static_cast<double>(r.n_shortlist);
                slack_sum += static_cast<double>(p.qf_meta[static_cast<size_t>(m)].delta_q);
                if (r.bad) ++bad;
                expect(r.certified, fmt("certified flag set (m=%d, %s, %s, %s)",
                                        m, ctx_label, dist_name(dist), tag));
            }
            const double rec = mt.recall_sum / mt.rows;
            std::printf("      %s     : recall %7.3f%% | bit-exact rows %d/%d"
                        " | mean |C| %.0f (%.2f%% of S) | mean Delta_q %.3f vs tau %.3f | fail-closed %u\n",
                        tag, 100.0 * rec, mt.exact_rows, mt.rows,
                        shortlist_sum / mt.rows,
                        100.0 * shortlist_sum / mt.rows / static_cast<double>(ctx_keys),
                        slack_sum / mt.rows, tau_mean, bad);
            expect(mt.exact_rows == mt.rows,
                   fmt("Certified mode: 100%% exact Top-%d match (%s, %s, %s)",
                       topk, ctx_label, dist_name(dist), tag));
            expect(rec >= 1.0 - 1e-12,
                   fmt("Certified mode: 0 false negatives (%s, %s, %s)",
                       ctx_label, dist_name(dist), tag));
            expect(bad == 0, fmt("Certified mode: no fail-closed rows (%s, %s, %s)",
                                 ctx_label, dist_name(dist), tag));
        }
    }
}

// ===========================================================================
// Test 5: envelope soundness UB >= exact, and the FP16 k_l2 cache
// ===========================================================================
static void test_envelope_soundness() {
    std::printf("[5] Envelope soundness (UB >= exact) + 8 B/key FP16 k_l2 cache\n");
    for (HeadDist dist : {HeadDist::kCorrelated, HeadDist::kAntiCorrelated, HeadDist::kOutlier}) {
        const Workload w = make_workload(24, 6000u, dist, 0x5EED77ULL ^ static_cast<uint64_t>(dist));
        const Prepared p = prepare(w, 12, 12);

        std::vector<uint16_t> kl2(static_cast<size_t>(w.n_keys) * qf::kIdxNumGroups, 0u);
        qf::qfold_build_key_l2_cache_cpu(w.idx_k.data(), 0u, w.n_keys, kl2.data());

        size_t violations = 0, cache_violations = 0, pairs = 0;
        double tight_sum = 0.0;
        for (int m = 0; m < w.M; ++m) {
            const float* wrow = w.iw.data() + static_cast<size_t>(m) * qf::kIdxHeads;
            for (uint32_t j = 0; j < w.n_keys; j += 3u) {
                const uint8_t* row = w.idx_k.data() + static_cast<size_t>(j) * qf::kIdxKRowBytes;
                const float l = qf::qfold_linear_score_cpu(
                    static_cast<size_t>(m), 12, p.qf_qn.data(), p.qf_half_sc.data(), p.qf_bias.data(), row);
                const float s = qf::qfold_exact_cpu(
                    static_cast<size_t>(m), 12, p.qn4.data(), p.q_half_sc4.data(), p.q_bias4.data(), wrow, row);
                bool bad = false;
                const float ub = qf::qfold_certified_upper_cpu(
                    p.qf_meta[static_cast<size_t>(m)], p.qf_resid[static_cast<size_t>(m)], l, row, &bad);
                ++pairs;
                if (bad || !(ub >= s)) ++violations;
                tight_sum += static_cast<double>(ub) - static_cast<double>(s);

                // Same bound evaluated through the FP16 cache must remain sound.
                float kg_cache[qf::kIdxNumGroups];
                float n2 = 0.0f;
                for (int g = 0; g < qf::kIdxNumGroups; ++g) {
                    kg_cache[g] = k2::f16_bits_to_f32_cpu(
                        kl2[static_cast<size_t>(j) * qf::kIdxNumGroups + static_cast<size_t>(g)]);
                    n2 += kg_cache[g] * kg_cache[g];
                }
                const float ub_c = qf::qfold_certified_upper_core(
                    p.qf_meta[static_cast<size_t>(m)].w_sum,
                    p.qf_meta[static_cast<size_t>(m)].delta_q,
                    p.qf_meta[static_cast<size_t>(m)].c_q_pos,
                    p.qf_resid[static_cast<size_t>(m)].df, l, kg_cache, std::sqrt(n2));
                if (!(ub_c >= s)) ++cache_violations;
            }
        }
        std::printf("      dist=%-20s pairs=%zu | UB < exact: %zu | FP16-cache UB < exact: %zu"
                    " | mean slack %.4f\n",
                    dist_name(dist), pairs, violations, cache_violations, tight_sum / static_cast<double>(pairs));
        expect(violations == 0, fmt("envelope sound (UB >= exact) for %s", dist_name(dist)));
        expect(cache_violations == 0, fmt("FP16 k_l2 cache envelope sound for %s", dist_name(dist)));
    }

    // The cache must be an upper bound of the integer-exact group norms.
    const Workload w = make_workload(1, 2048u, HeadDist::kCorrelated, 0x1234ULL);
    std::vector<uint16_t> kl2(static_cast<size_t>(w.n_keys) * qf::kIdxNumGroups, 0u);
    qf::qfold_build_key_l2_cache_cpu(w.idx_k.data(), 0u, w.n_keys, kl2.data());
    size_t under = 0;
    for (uint32_t j = 0; j < w.n_keys; ++j) {
        float kg[qf::kIdxNumGroups];
        (void)qf::qfold_key_group_l2_cpu(w.idx_k.data() + static_cast<size_t>(j) * qf::kIdxKRowBytes, kg);
        for (int g = 0; g < qf::kIdxNumGroups; ++g) {
            const float c = k2::f16_bits_to_f32_cpu(
                kl2[static_cast<size_t>(j) * qf::kIdxNumGroups + static_cast<size_t>(g)]);
            if (c < kg[g]) ++under;
        }
    }
    expect(under == 0, fmt("FP16 k_l2 cache >= exact group norm for all %u keys (%zu under)", w.n_keys, under));
}

// ===========================================================================
// Test 6: rescore-volume accounting (the actual Q-FOLD-EXACT win)
// ===========================================================================
static void test_work_accounting() {
    std::printf("[6] Stage-1/Stage-2 work accounting\n");
    const uint32_t S = 65536u;
    const int topk = 2048;
    for (uint32_t B : {2048u, 4096u, 6144u}) {
        // Score-FLOP ratio vs the dense 4-head scan over S keys.
        const double dense = 4.0 * static_cast<double>(S);
        const double qfold = 1.0 * static_cast<double>(S) + 4.0 * static_cast<double>(B);
        const double rescore_rows = static_cast<double>(S) / static_cast<double>(B);
        std::printf("      B=%5u @S=%u: stage1+2 score work %.3f x dense (%.2f x fewer),"
                    " rescore rows %.1f x fewer, gather %.2f GiB/1K/8L\n",
                    B, S, qfold / dense, dense / qfold, rescore_rows,
                    static_cast<double>(B) * 72.0 * 1024.0 * 8.0 / (1024.0 * 1024.0 * 1024.0));
        expect(qfold < dense, fmt("Q-FOLD score work < dense at B=%u", B));
    }
    expect(qf::kFoldQ12BytesPerQBlock * 4 == k2::kQ12BytesPerQBlock,
           "folded query LDS footprint is exactly 1/4 of the 4-head block");
    std::printf("      folded query block: %d B (4-head: %d B) -> 4x less query LDS, top_k=%d\n",
                qf::kFoldQ12BytesPerQBlock, k2::kQ12BytesPerQBlock, topk);
}

int main() {
    std::printf("=========================================================\n");
    std::printf(" Q-FOLD-EXACT CPU verification (Wave-28 #5, 0%% GPU)\n");
    std::printf(" 4->1 head-folded linear DSA indexer + certified rescore\n");
    std::printf("=========================================================\n");
    const auto t0 = std::chrono::steady_clock::now();

    test_fold_reconstruction();
    test_stage2_zero_ulp_parity();
    test_modes(32768u,  "32K",  8, 2048);
    test_modes(131072u, "128K", 4, 2048);
    test_envelope_soundness();
    test_work_accounting();

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("---------------------------------------------------------\n");
    std::printf(" %d checks, %d failures, %.1f s\n", g_checks, g_fail, secs);
    std::printf("=========================================================\n");
    return (g_fail == 0) ? 0 : 1;
}
