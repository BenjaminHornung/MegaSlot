// Wave-147-D CPU-only verification suite (0% GPU, zero :4481/:4482 contact).
// Covers:
//   - Pillar 1 (V22-B1): Exact Birkhoff-von Neumann doubly-stochastic OCuLink/DMA
//                        TDM switch (substochastic slack completion, 20 skewed burst
//                        matrices each for N=4 & N=8, max_recon_err < 1e-13,
//                        max_sum_err < 1e-14, K <= (N-1)^2 + 1, 0 collisions,
//                        100% exact capacity, finite-slot throughput vs Greedy & RR).
//   - Pillar 2 (V22-B2): Rateless GF(256) (poly = 0x11D) fountain 0-RTT KV-page
//                        streamer (255/255 inv, 0/65,536 mul errors, full-dense
//                        64x64 repair-only GE decode, arbitrary page sizes
//                        64 B / 513 B / 64 KiB, 600/600 byte-exact reconstructions
//                        across Gilbert-Elliott p_loss in {0.02, 0.08, 0.15} at
//                        0 retransmit RTTs, >= 2.0x speedup vs stop-and-wait ARQ).
//   - Pillar 3 (H161C):  HYBRID_MIN8 starvation-proof global cold-expert floor
//                        (synthetic + fail-closed + HotPerm inv_perm invariance +
//                        real 13-Wave 7,515,791,065 hits across K in
//                        {448, 896, 1400, 1736, 1792, 2688}).
//   - Settings registry: all 3 new flags registered, default "0", 0 duplicates.

#include "nemochonk_w146_c_global_cold_and_l2_lora.hpp"
#include "nemochonk_w147_d_bvn_fountain_and_hybcold.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace w146c = hf::nemochonk::w146c;
namespace w147d = hf::nemochonk::w147d;

static int g_checks = 0;

static void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::abort();
    }
}

// =============================================================================
// Pillar 1: V22-B1 Exact Birkhoff-von Neumann OCuLink/DMA TDM Switch
// =============================================================================
static void test_bvn_substochastic_and_fail_closed() {
    // 4x4 substochastic matrix (row sums <= 0.75, col sums <= 0.80).
    const std::vector<double> m_sub = {
        0.30, 0.10, 0.05, 0.00,
        0.00, 0.40, 0.20, 0.10,
        0.10, 0.05, 0.35, 0.05,
        0.20, 0.10, 0.00, 0.45,
    };
    std::vector<double> ds;
    std::string err;
    check(w147d::complete_substochastic_slack(m_sub, 4, ds, 1e-12, &err),
          "substochastic slack completion ok");
    double err_r = 0.0;
    double err_c = 0.0;
    w147d::doubly_stochastic_errors(ds, 4, err_r, err_c);
    check(err_r < 1e-13 && err_c < 1e-13, "completed matrix is exact doubly-stochastic");
    for (size_t i = 0; i < 16u; ++i) {
        check(ds[i] + 1e-15 >= m_sub[i], "slack completion dominates original substochastic entry");
    }

    const auto dec = w147d::bvn_decompose_substochastic(m_sub, 4);
    check(dec.ok, "bvn_decompose_substochastic ok");
    check(dec.max_recon_err < 1e-13, "substochastic BvN max_recon_err < 1e-13");
    check(dec.max_sum_err < 1e-14, "substochastic BvN max_sum_err < 1e-14");
    check(static_cast<int>(dec.perms.size()) <= 10, "substochastic BvN K <= 10 for N=4");

    // Verify BvN schedule preserves every original (i,j) demand rate.
    std::vector<double> rate(16, 0.0);
    for (size_t k = 0; k < dec.perms.size(); ++k) {
        for (int i = 0; i < 4; ++i) {
            rate[static_cast<size_t>(i * 4 + dec.perms[k][static_cast<size_t>(i)])] += dec.weights[k];
        }
    }
    for (size_t i = 0; i < 16u; ++i) {
        check(rate[i] + 1e-13 >= m_sub[i], "BvN schedule covers all substochastic flows");
    }

    // Fail-closed checks.
    std::vector<double> bad_row = m_sub;
    bad_row[0] = 0.90;  // row 0 sum = 1.05 > 1.0
    check(!w147d::complete_substochastic_slack(bad_row, 4, ds, 1e-12, &err),
          "reject row sum > 1.0 in slack completion");
    std::vector<double> bad_neg = m_sub;
    bad_neg[3] = -0.01;
    check(!w147d::complete_substochastic_slack(bad_neg, 4, ds, 1e-12, &err),
          "reject negative entry in slack completion");
    check(!w147d::bvn_decompose(m_sub, 4).ok,
          "reject non-doubly-stochastic matrix in bvn_decompose");
    check(!w147d::bvn_decompose({}, 0).ok, "reject N=0 in bvn_decompose");

    // Caratheodory nullspace reduction check with redundant doubly-stochastic mix.
    const std::vector<double> uniform4(16, 0.25);
    const auto u_dec = w147d::bvn_decompose(uniform4, 4);
    check(u_dec.ok && static_cast<int>(u_dec.perms.size()) <= 10,
          "uniform 4x4 BvN ok and K <= 10");
    check(u_dec.max_recon_err < 1e-13 && u_dec.max_sum_err < 1e-14,
          "uniform 4x4 BvN exact");
}

static void test_bvn_skewed_burst_matrices() {
    // Anchor skew to 12W/13W top-32 share (~30.75% / 30.82%).
    constexpr double kMeanTop32Share = 0.3075;
    const double hot_bias = 2.0 + 3.0 * kMeanTop32Share;

    const int ns[2] = {4, 8};
    const uint64_t seeds[2] = {0x22B104ULL, 0x22B108ULL};

    std::printf("[w147d] V22-B1 BvN Switch (20 skewed burst matrices each):\n");
    for (int idx_n = 0; idx_n < 2; ++idx_n) {
        const int n = ns[idx_n];
        const uint64_t seed = seeds[idx_n];
        const int bvn_bound = w147d::bvn_caratheodory_bound(n);
        const auto mats = w147d::generate_skewed_burst_matrices(n, 20, seed, hot_bias);
        check(mats.size() == 20u, "generated 20 skewed burst matrices");

        double max_recon_err = 0.0;
        double max_sum_err = 0.0;
        int min_perms = std::numeric_limits<int>::max();
        int max_perms = 0;
        int tot_perms = 0;
        uint64_t tot_collisions = 0ULL;
        double sum_greedy = 0.0;
        double sum_rr = 0.0;
        double sum_rr_cap = 0.0;
        double sum_bvn_cap = 0.0;
        double sum_bvn_fin = 0.0;

        for (size_t i = 0; i < mats.size(); ++i) {
            const auto dec = w147d::bvn_decompose(mats[i], n);
            check(dec.ok, "BvN decomposition ok");
            check(dec.max_recon_err < 1e-13, "BvN max|sum c_k P_k - M| < 1e-13");
            check(dec.max_sum_err < 1e-14, "BvN |sum c_k - 1| < 1e-14");
            const int k_perms = static_cast<int>(dec.perms.size());
            check(k_perms <= bvn_bound, "BvN K <= (N-1)^2 + 1");

            for (size_t p_idx = 0; p_idx < dec.perms.size(); ++p_idx) {
                check(dec.weights[p_idx] > 0.0, "BvN weights strictly positive");
                check(w147d::is_valid_permutation(dec.perms[p_idx], n),
                      "BvN permutation strictly collision-free bijection");
            }

            max_recon_err = std::max(max_recon_err, dec.max_recon_err);
            max_sum_err = std::max(max_sum_err, dec.max_sum_err);
            min_perms = std::min(min_perms, k_perms);
            max_perms = std::max(max_perms, k_perms);
            tot_perms += k_perms;

            const auto sim = w147d::simulate_crossbar_switch(
                mats[i], n, dec, /*n_slots=*/1000, seed + static_cast<uint64_t>(i) * 97ULL);
            tot_collisions += sim.bvn_collisions;
            sum_greedy += sim.greedy_tput;
            sum_rr += sim.rr_tput;
            sum_rr_cap += sim.rr_analytic_cap;
            sum_bvn_cap += sim.bvn_exact_cap;
            sum_bvn_fin += sim.bvn_finite_tput;
        }

        const double greedy_pct = 100.0 * sum_greedy / 20.0;
        const double rr_pct = 100.0 * sum_rr / 20.0;
        const double rr_cap_pct = 100.0 * sum_rr_cap / 20.0;
        const double bvn_cap_pct = 100.0 * sum_bvn_cap / 20.0;
        const double bvn_fin_pct = 100.0 * sum_bvn_fin / 20.0;
        const double avg_perms = static_cast<double>(tot_perms) / 20.0;

        check(tot_collisions == 0ULL, "BvN TDM switch has 0 port collisions");
        check(std::abs(bvn_cap_pct - 100.0) < 1e-11, "BvN exact capacity == 100.00%");
        check(bvn_fin_pct > greedy_pct + 10.0, "BvN finite-slot throughput beats greedy by >10 pp");
        check(bvn_fin_pct > rr_pct + 25.0, "BvN finite-slot throughput beats oblivious RR by >25 pp");

        std::printf(
            "  N=%d: max_err=%.3e sum_err=%.3e K=[%d, %.2f, %d]<=%d col=%llu "
            "greedy=%.2f%% RR=%.2f%%(cap %.2f%%) BvN_exact=%.2f%% BvN_1000=%.2f%%\n",
            n, max_recon_err, max_sum_err, min_perms, avg_perms, max_perms, bvn_bound,
            static_cast<unsigned long long>(tot_collisions),
            greedy_pct, rr_pct, rr_cap_pct, bvn_cap_pct, bvn_fin_pct);
    }
}

// =============================================================================
// Pillar 2: V22-B2 Rateless GF(256) (0x11D) Fountain 0-RTT KV-Page Streamer
// =============================================================================
static void test_gf256_field_and_dense_and_pagesizes() {
    // 1. Exact GF(256) field verification: 255/255 inverses & 0/65,536 mul errors.
    int inv_ok = 0;
    for (int a = 1; a < 256; ++a) {
        bool ok = false;
        const uint8_t inv = w147d::gf256_inv(static_cast<uint8_t>(a), &ok);
        if (ok && w147d::gf256_mul(static_cast<uint8_t>(a), inv) == 1u) ++inv_ok;
        bool div_ok = false;
        const uint8_t q = w147d::gf256_div(1u, static_cast<uint8_t>(a), &div_ok);
        check(div_ok && q == inv, "gf256_div(1, a) == gf256_inv(a)");
    }
    check(inv_ok == 255, "GF(256) multiplicative inverse 255/255 exact");

    bool zero_ok = true;
    check(w147d::gf256_inv(0u, &zero_ok) == 0u && !zero_ok, "gf256_inv(0) fails closed");
    zero_ok = true;
    check(w147d::gf256_div(7u, 0u, &zero_ok) == 0u && !zero_ok, "gf256_div(_,0) fails closed");

    int mul_errors = 0;
    for (int a = 0; a < 256; ++a) {
        for (int b = 0; b < 256; ++b) {
            if (w147d::gf256_mul(static_cast<uint8_t>(a), static_cast<uint8_t>(b)) !=
                w147d::gf256_mul_peasant(static_cast<uint8_t>(a), static_cast<uint8_t>(b))) {
                ++mul_errors;
            }
        }
    }
    check(mul_errors == 0, "GF(256) 0/65,536 table-vs-peasant multiplication errors");

    // 2. Full-dense 64x64 repair-only decode exact (0 systematic, 66 repair symbols).
    constexpr int k = w147d::kFountainDefaultK;
    w147d::SplitMix64 rng_dense(0x22B2DE5EULL);
    auto make_pages = [&](size_t page_len, w147d::SplitMix64& r) {
        std::vector<std::vector<uint8_t>> ps(static_cast<size_t>(k), std::vector<uint8_t>(page_len));
        for (int i = 0; i < k; ++i) {
            for (size_t b = 0; b < page_len; ++b) {
                ps[static_cast<size_t>(i)][b] = static_cast<uint8_t>(r.next_bound(256ULL));
            }
        }
        return ps;
    };

    {
        const size_t page_len = 64u;
        const auto dense_pages = make_pages(page_len, rng_dense);
        std::vector<w147d::Gf256RepairSymbol> reps;
        reps.reserve(static_cast<size_t>(k + 2));
        for (int j = 0; j < k + 2; ++j) {
            w147d::Gf256RepairSymbol sym;
            sym.coeffs = w147d::gf256_repair_coeffs(k, j, 0x7777ULL);
            check(w147d::gf256_encode_repair(dense_pages, page_len, sym.coeffs, sym.payload),
                  "dense repair encode ok");
            reps.push_back(std::move(sym));
        }
        const std::vector<uint8_t> no_sys(static_cast<size_t>(k), uint8_t{0});
        const std::vector<std::vector<uint8_t>> empty_sys(static_cast<size_t>(k));
        std::vector<std::vector<uint8_t>> rec;
        check(w147d::gf256_gaussian_decode(k, page_len, no_sys, empty_sys, reps, rec),
              "full-dense 64x64 repair-only decode ok");
        check(rec == dense_pages, "full-dense 64x64 repair-only decode byte-exact");

        // Fail-closed: insufficient repair equations must return false.
        std::vector<w147d::Gf256RepairSymbol> short_reps(reps.begin(), reps.begin() + 63);
        check(!w147d::gf256_gaussian_decode(k, page_len, no_sys, empty_sys, short_reps, rec),
              "fail-closed when repair count < missing count");

        // Fail-closed: rank-deficient duplicate equations must return false.
        std::vector<w147d::Gf256RepairSymbol> dup_reps;
        dup_reps.reserve(static_cast<size_t>(k));
        for (int j = 0; j < k; ++j) dup_reps.push_back(reps[0]);
        check(!w147d::gf256_gaussian_decode(k, page_len, no_sys, empty_sys, dup_reps, rec),
              "fail-closed on rank-deficient repair matrix");
    }

    // 3. Arbitrary page sizes: 64 B, 513 B (non-power-of-two), and full 64 KiB (65,536 B).
    for (size_t page_len : {size_t{64}, size_t{513}, size_t{65536}}) {
        check(w147d::gf256_is_supported_page_size(page_len), "page_len within 64 B..64 KiB");
        w147d::SplitMix64 rng_p(0x99887766ULL ^ static_cast<uint64_t>(page_len));
        const auto pages = make_pages(page_len, rng_p);
        std::vector<uint8_t> sys_present(static_cast<size_t>(k), uint8_t{1});
        std::vector<std::vector<uint8_t>> sys_pages(static_cast<size_t>(k));
        // Drop a 5-page burst (indices 10..14).
        for (int i = 0; i < k; ++i) {
            if (i >= 10 && i < 15) {
                sys_present[static_cast<size_t>(i)] = 0u;
            } else {
                sys_pages[static_cast<size_t>(i)] = pages[static_cast<size_t>(i)];
            }
        }
        std::vector<w147d::Gf256RepairSymbol> reps;
        for (int j = 0; j < 5; ++j) {
            w147d::Gf256RepairSymbol sym;
            sym.coeffs = w147d::gf256_repair_coeffs(k, j, 0x123456ULL + page_len);
            check(w147d::gf256_encode_repair(pages, page_len, sym.coeffs, sym.payload),
                  "arbitrary page size repair encode ok");
            reps.push_back(std::move(sym));
        }
        std::vector<std::vector<uint8_t>> rec;
        check(w147d::gf256_gaussian_decode(k, page_len, sys_present, sys_pages, reps, rec),
              "arbitrary page size decode ok");
        check(rec == pages, "arbitrary page size decode byte-exact");
    }

    std::printf("[w147d] V22-B2 GF(256) 0x11D axioms: inv=%d/255 mul_err=%d/65536 dense_64x64=EXACT "
                "pagesizes={64B,513B,64KiB}=EXACT\n", inv_ok, mul_errors);
}

static void test_gf256_fountain_600_trials_and_arq_speedup() {
    constexpr int k = w147d::kFountainDefaultK;
    constexpr size_t page_len = 64u;  // 64 B KV page slice across all 600 burst trials
    constexpr int n_trials = 200;
    constexpr double mean_burst = 3.0;
    constexpr int rs_n = 80;
    const double p_losses[3] = {0.02, 0.08, 0.15};

    int total_exact = 0;
    std::printf("[w147d] V22-B2 GF(256) Fountain 0-RTT (k=64, 200 trials/p_loss, L_burst=3.0, "
                "11,316.2 MiB @ 6.20 GB/s, 15 us RTT):\n");

    for (int p_idx = 0; p_idx < 3; ++p_idx) {
        const double p_loss = p_losses[p_idx];
        w147d::SplitMix64 rng(0x22B20000ULL + static_cast<uint64_t>(p_idx) * 10007ULL);

        int uncoded_ok = 0;
        int rs_ok = 0;
        int fountain_ok = 0;
        int byte_exact = 0;
        uint64_t arq_total_tx = 0ULL;
        uint64_t arq_total_rtts = 0ULL;
        std::vector<int> fnt_tx;
        std::vector<int> fnt_rx;
        fnt_tx.reserve(n_trials);
        fnt_rx.reserve(n_trials);

        const int max_stream = k + 64;
        for (int tr = 0; tr < n_trials; ++tr) {
            std::vector<std::vector<uint8_t>> pages(static_cast<size_t>(k),
                                                    std::vector<uint8_t>(page_len));
            for (int i = 0; i < k; ++i) {
                for (size_t b = 0; b < page_len; ++b) {
                    pages[static_cast<size_t>(i)][b] = static_cast<uint8_t>(rng.next_bound(256ULL));
                }
            }
            const auto lost = w147d::gilbert_elliott_burst_erasure(max_stream, p_loss, mean_burst, rng);

            // (1) Uncoded
            int sys_lost = 0;
            for (int i = 0; i < k; ++i) sys_lost += lost[static_cast<size_t>(i)] ? 1 : 0;
            if (sys_lost == 0) ++uncoded_ok;

            // (2) Stop-and-Wait ARQ
            uint64_t tx_arq = 0ULL;
            uint64_t rtts_arq = 0ULL;
            for (int i = 0; i < k; ++i) {
                ++tx_arq;
                ++rtts_arq;
                if (lost[static_cast<size_t>(i)]) {
                    for (;;) {
                        ++tx_arq;
                        ++rtts_arq;
                        if (rng.next_double() >= p_loss) break;
                    }
                }
            }
            arq_total_tx += tx_arq;
            arq_total_rtts += rtts_arq;

            // (3) Fixed RS(80, 64)
            int rs_surv = 0;
            for (int i = 0; i < rs_n; ++i) rs_surv += lost[static_cast<size_t>(i)] ? 0 : 1;
            if (rs_surv >= k) ++rs_ok;

            // (4) Rateless GF(256) Fountain 0-RTT
            std::vector<uint8_t> sys_present(static_cast<size_t>(k), uint8_t{0});
            std::vector<std::vector<uint8_t>> sys_pages(static_cast<size_t>(k));
            int n_present = 0;
            for (int i = 0; i < k; ++i) {
                if (!lost[static_cast<size_t>(i)]) {
                    sys_present[static_cast<size_t>(i)] = 1u;
                    sys_pages[static_cast<size_t>(i)] = pages[static_cast<size_t>(i)];
                    ++n_present;
                }
            }
            const int n_miss = k - n_present;
            std::vector<w147d::Gf256RepairSymbol> rec_repairs;
            std::vector<std::vector<uint8_t>> rec_pages;
            int tx_count = k;
            bool decoded = false;
            const uint64_t blk_seed =
                0x55AA0000ULL + static_cast<uint64_t>(p_idx) * 1000ULL + static_cast<uint64_t>(tr);

            if (n_miss == 0) {
                decoded = true;
                rec_pages = sys_pages;
            } else {
                int rep_j = 0;
                while (tx_count < max_stream) {
                    const bool is_lost = (lost[static_cast<size_t>(tx_count)] != 0u);
                    ++tx_count;
                    if (!is_lost) {
                        w147d::Gf256RepairSymbol sym;
                        sym.coeffs = w147d::gf256_repair_coeffs(k, rep_j, blk_seed);
                        check(w147d::gf256_encode_repair(pages, page_len, sym.coeffs, sym.payload),
                              "fountain repair encode ok");
                        rec_repairs.push_back(std::move(sym));
                        if (static_cast<int>(rec_repairs.size()) >= n_miss) {
                            if (w147d::gf256_gaussian_decode(
                                    k, page_len, sys_present, sys_pages, rec_repairs, rec_pages)) {
                                decoded = true;
                                break;
                            }
                        }
                    }
                    ++rep_j;
                }
            }
            if (decoded) {
                ++fountain_ok;
                if (rec_pages == pages) {
                    ++byte_exact;
                    ++total_exact;
                }
                fnt_tx.push_back(tx_count);
                fnt_rx.push_back(n_present + static_cast<int>(rec_repairs.size()));
            } else {
                fnt_tx.push_back(max_stream);
                fnt_rx.push_back(k);
            }
        }

        double mean_tx = 0.0;
        double mean_rx = 0.0;
        for (int v : fnt_tx) mean_tx += static_cast<double>(v);
        for (int v : fnt_rx) mean_rx += static_cast<double>(v);
        mean_tx /= static_cast<double>(n_trials);
        mean_rx /= static_cast<double>(n_trials);

        std::vector<int> tx_sorted = fnt_tx;
        std::sort(tx_sorted.begin(), tx_sorted.end());
        const size_t idx_995 = static_cast<size_t>(std::ceil(0.995 * n_trials)) - 1u;
        const int m_995 = tx_sorted[idx_995];
        const int m_100 = tx_sorted.back();

        const double eps_rx_pct = 100.0 * (mean_rx - k) / static_cast<double>(k);
        const double eps_tx_pct = 100.0 * (mean_tx - k) / static_cast<double>(k);
        const double arq_tx_pp = (static_cast<double>(arq_total_tx) / n_trials) / k;
        const double arq_rtt_pp = (static_cast<double>(arq_total_rtts) / n_trials) / k;
        const double arq_rtts_blk = static_cast<double>(arq_total_rtts) / n_trials;

        const auto tm = w147d::compute_fountain_spill_timing(
            k, rs_n, arq_tx_pp, arq_rtt_pp, mean_tx);

        check(fountain_ok == n_trials, "200/200 fountain decodes succeed at p_loss");
        check(byte_exact == n_trials, "200/200 fountain decodes are byte-exact at p_loss");
        check(tm.speedup_vs_arq >= 2.0, "GF(256) fountain spill speedup >= 2.0x vs ARQ");

        std::printf(
            "  p=%.2f: uncoded=%.1f%% RS(80,64)=%.1f%% GF256=%d/%d (0 RTT vs ARQ %.1f RTT) "
            "eps_rx=%.3f%% eps_tx=%.2f%% m995=%d m100=%d "
            "spill[ARQ=%.3fs RS=%.3fs Fnt=%.3fs] speedup=%.2fx\n",
            p_loss,
            100.0 * uncoded_ok / n_trials,
            100.0 * rs_ok / n_trials,
            byte_exact, n_trials,
            arq_rtts_blk,
            eps_rx_pct, eps_tx_pct,
            m_995, m_100,
            tm.arq_spill_s, tm.rs_spill_s, tm.fountain_spill_s,
            tm.speedup_vs_arq);
    }

    check(total_exact == 600, "600/600 total byte-exact GF(256) KV reconstructions");
}

// =============================================================================
// Pillar 3: H161C HYBRID_MIN8 Starvation-Proof Global Cold-Expert Floor
// =============================================================================
static void test_hybrid_min_synthetic_and_fail_closed() {
    // 2 layers x 4 experts; layer 0 cold-heavy, layer 1 hot-heavy.
    const std::vector<uint64_t> hits_orig = {1, 1, 2, 100, 50, 55, 60, 65};

    // Pure global cold_slots=3 picks all 3 from L0: (0,0)=1, (0,1)=1, (0,2)=2 -> L1 starved (0 slots)!
    const auto pure = w146c::select_global_cold_experts(hits_orig, 2, 4, 3);
    check(pure.ok && pure.per_layer_cold_count[0] == 3 && pure.per_layer_cold_count[1] == 0,
          "pure global starves layer 1");

    // min_per_layer=0 must match pure global bit-identically.
    const auto hyb0 = w146c::select_global_cold_experts_hybrid_min(hits_orig, 2, 4, 3, 0);
    check(hyb0.ok && hyb0.is_cold_orig == pure.is_cold_orig &&
              hyb0.global_cold_hits == pure.global_cold_hits &&
              hyb0.upload_order_new == pure.upload_order_new,
          "min_per_layer=0 identical to select_global_cold_experts");

    // min_per_layer=1 reserves (0,0)=1 and (1,0)=50, then picks globally coldest remaining (0,1)=1.
    const auto hyb1 = w146c::select_global_cold_experts_hybrid_min(hits_orig, 2, 4, 3, 1);
    check(hyb1.ok, "hybrid_min=1 ok");
    check(hyb1.per_layer_cold_count[0] == 2 && hyb1.per_layer_cold_count[1] == 1,
          "hybrid_min=1 eliminates layer 1 starvation");
    check(hyb1.global_cold_hits == 52ULL, "hybrid_min=1 exact cold hits == 1+1+50 == 52");
    check(hyb1.upload_order_new.size() == 8u, "hybrid_min=1 upload_order_new full size");

    // HotPerm inv_perm invariance.
    const std::vector<std::vector<int32_t>> perm = {{3, 2, 1, 0}, {2, 0, 3, 1}};
    std::vector<std::vector<int32_t>> inv_perm;
    std::string err;
    check(w146c::build_inv_perm_from_perm(perm, 2, 4, inv_perm, &err), "build_inv_perm ok");
    const auto hyb1_hp =
        w146c::select_global_cold_experts_hybrid_min(hits_orig, 2, 4, 3, 1, inv_perm);
    check(hyb1_hp.ok && hyb1_hp.is_cold_orig == hyb1.is_cold_orig &&
              hyb1_hp.global_cold_hits == hyb1.global_cold_hits,
          "hybrid_min=1 HotPerm invariance exact");

    // Fail-closed checks.
    check(!w146c::select_global_cold_experts_hybrid_min(hits_orig, 2, 4, 3, 2).ok,
          "fail-closed when L * min_per_layer > cold_slots (2*2=4 > 3)");
    check(!w146c::select_global_cold_experts_hybrid_min(hits_orig, 2, 4, 3, -1).ok,
          "fail-closed on min_per_layer < 0");
    check(!w146c::select_global_cold_experts_hybrid_min(hits_orig, 2, 4, 8, 5).ok,
          "fail-closed on min_per_layer > E");
    check(!w146c::select_global_cold_experts_hybrid_min(hits_orig, 0, 4, 4, 1).ok,
          "fail-closed on L <= 0");
    check(!w146c::select_global_cold_experts_hybrid_min(hits_orig, 3, 4, 4, 1).ok,
          "fail-closed on hits_orig size mismatch");
}

static void test_hybrid_min_real_13waves() {
    const std::string path = "/home/hornung/AI/scratch/w145_rocket/live_expert_hits_13waves.json";
    std::ifstream probe(path);
    if (!probe) {
        std::printf("[w147d] SKIP real 13-Wave JSON check (file not present: %s)\n", path.c_str());
        return;
    }
    probe.close();

    std::vector<uint64_t> hits;
    std::string err;
    check(w146c::load_expert_hits_counts_json_minimal(path, 28, 512, hits, &err),
          "load real 13-Wave live_expert_hits_13waves.json");

    struct Case {
        int k_total;
        int min_floor;
    };
    const Case cases[] = {
        {448, 4},
        {896, 8},
        {1400, 8},
        {1736, 8},
        {1792, 8},
        {2688, 8},
    };

    std::printf("[w147d] H161C HYBRID_MIN* on REAL 13-Wave (7,515,791,065 hits, 28x512):\n");
    for (const auto& tc : cases) {
        const auto pure = w146c::select_global_cold_experts(hits, 28, 512, tc.k_total);
        const auto hyb =
            w146c::select_global_cold_experts_hybrid_min(hits, 28, 512, tc.k_total, tc.min_floor);
        check(pure.ok && hyb.ok, "13-Wave pure & hybrid ok");
        check(pure.total_hits == 7515791065ULL && hyb.total_hits == 7515791065ULL,
              "exact 13-Wave total_hits == 7,515,791,065");
        check(hyb.cold_slots_selected == tc.k_total, "exact cold_slots selected");

        int p_min = 999999, p_max = 0, p_zeros = 0, p_lt8 = 0;
        int h_min = 999999, h_max = 0, h_zeros = 0, h_lt_floor = 0;
        for (int l = 0; l < 28; ++l) {
            const int pc = pure.per_layer_cold_count[static_cast<size_t>(l)];
            const int hc = hyb.per_layer_cold_count[static_cast<size_t>(l)];
            p_min = std::min(p_min, pc);
            p_max = std::max(p_max, pc);
            if (pc == 0) ++p_zeros;
            if (pc < 8) ++p_lt8;
            h_min = std::min(h_min, hc);
            h_max = std::max(h_max, hc);
            if (hc == 0) ++h_zeros;
            if (hc < tc.min_floor) ++h_lt_floor;
        }
        check(h_zeros == 0 && h_lt_floor == 0 && h_min >= tc.min_floor,
              "HYBRID_MIN* eliminates 0-slot and sub-floor starvation");
        check(hyb.global_cold_hits < hyb.uniform_cold_hits,
              "HYBRID_MIN* strictly beats uniform per-layer");

        const double cut_retained_pct =
            100.0 * (hyb.reduction_vs_uniform_pct / pure.reduction_vs_uniform_pct);
        std::printf(
            "  K=%4d (min=%d): uni=%.4f%% | pure=%.4f%% (-%.2f%%, min=%d max=%d zero=%d <8=%d) | "
            "HYB=%.4f%% (-%.2f%%, retained=%.2f%%, min=%d max=%d zero=%d)\n",
            tc.k_total, tc.min_floor,
            pure.uniform_cold_hit_pct,
            pure.global_cold_hit_pct, pure.reduction_vs_uniform_pct, p_min, p_max, p_zeros, p_lt8,
            hyb.global_cold_hit_pct, hyb.reduction_vs_uniform_pct, cut_retained_pct,
            h_min, h_max, h_zeros);

        if (tc.k_total <= 1792) {
            check(hyb.reduction_vs_uniform_pct >= 65.0,
                  "HYBRID_MIN* keeps >= 65% cold-hit reduction vs uniform for K<=1792");
        }
        check(cut_retained_pct >= 93.0,
              "HYBRID_MIN* preserves >= 93% of pure global cold-hit reduction");
    }

    // Fail-closed on real 13-Wave shape: 28 * 17 = 476 > 448.
    check(!w146c::select_global_cold_experts_hybrid_min(hits, 28, 512, 448, 17).ok,
          "fail-closed 28*17=476 > 448");
}

// =============================================================================
// Pillar 4: Settings registry verification (all 3 new flags default "0")
// =============================================================================
static void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    for (const auto& s : reg) {
        if (!seen.insert(s.name).second) {
            std::fprintf(stderr, "[FAIL] duplicate setting name: %s\n", s.name);
            std::abort();
        }
    }

    for (const char* bname : {
             "NEFON_OCULINK_BVN_TDM_SWITCH",
             "NEFON_OCULINK_GF256_FOUNTAIN",
         }) {
        const auto* spec = hf::settings::find_spec(bname);
        check(spec != nullptr, "new bool flag must exist in settings_registry");
        check(spec->type == hf::settings::Type::Bool, "new flag must be Bool");
        check(std::string(spec->default_value) == "0", "new flag must default to \"0\"");
    }

    const auto* min_spec = hf::settings::find_spec("NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER");
    check(min_spec != nullptr, "NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER must exist");
    check(min_spec->type == hf::settings::Type::Int, "NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER must be Int");
    check(std::string(min_spec->default_value) == "0",
          "NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER must default to \"0\"");

    std::printf("[w147d] settings_registry ok: total=%zu (3 new default-\"0\" flags, 0 dupes)\n",
                reg.size());
}

int main() {
    test_bvn_substochastic_and_fail_closed();
    test_bvn_skewed_burst_matrices();
    test_gf256_field_and_dense_and_pagesizes();
    test_gf256_fountain_600_trials_and_arq_speedup();
    test_hybrid_min_synthetic_and_fail_closed();
    test_hybrid_min_real_13waves();
    test_settings_registry();
    std::printf("[PASS] test_w147_d_bvn_fountain_hybcold_cpu: %d checks passed!\n", g_checks);
    return 0;
}
