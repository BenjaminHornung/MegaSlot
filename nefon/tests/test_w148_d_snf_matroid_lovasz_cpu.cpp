// Wave-148-D CPU-only verification suite (0% GPU, zero :4481/:4482 contact).
// Covers:
//   - Pillar 1 (V23-C):  Exact __int128 HNF/SNF compiler verifier over Z (ZERO floats),
//                        40/40 matrices (2x2..5x5, rect & square), >2^100 big-int &
//                        overflow fail-closed guards, 8x8 smoke, 30-tile EXL3/WMMA/
//                        BW16/GDP-H3 LDS(32) & GDDR6(24) brute-force check (0/30
//                        mismatches, < 5 us/tile).
//   - Pillar 2 (V23-B1): Exact Edmonds/Frank weighted matroid-intersection dual-GPU
//                        co-scheduler (0/25 brute-force mismatches E=14..16, >=20%
//                        vs greedy on 12 contention traps & full E=48 XTX/Pro-VII
//                        real-12W benchmark, < 500 us, 0 cap breaches).
//   - Pillar 3 (V23-B2): Exact continuous Lovasz-extension submodular B=4 cache
//                        selector (0/300 submod violations, 0.0 hypercube error,
//                        0/80 Jensen convexity violations vs 40/40 on |S|^2,
//                        >=60% gain vs naive modular Top-K, exact (1-1/e) vs C(14,5),
//                        exact SFM n=12 matching all 4,096 subsets).
//   - Settings registry: all 3 new flags registered, default "0", 0 duplicates.

#include "nemochonk_w148_d_snf_matroid_lovasz.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace w148d = hf::nemochonk::w148d;

static int g_checks = 0;

static void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::abort();
    }
}

// Exact read-only pinned statistics from live_expert_hits_12waves.json
// SHA-256 = 1f9e031bfb415ec75f53b83769ba5a46ef5c41cf324b71d09edec5b355f6e8fc
// Total hits = 6,659,355,913 (28 layers x 512 experts, moe_hotperm_mapped_to_original=true).
static constexpr std::array<double, 28> k12WLayerTotals = {
    236279618.0, 229482998.0, 233038240.0, 238533917.0, 235653888.0, 235483168.0, 240730435.0,
    240447797.0, 237566952.0, 240370419.0, 241505223.0, 240769143.0, 241194975.0, 241489484.0,
    240726467.0, 239200242.0, 239606399.0, 240657237.0, 238649334.0, 236002991.0, 236926864.0,
    237857764.0, 238038142.0, 236246270.0, 235550380.0, 236994980.0, 234990435.0, 235362151.0,
};

static constexpr std::array<double, 28> k12WLayerTop32Ratio = {
    0.163980555445, 0.209384034629, 0.203864228463, 0.219287523795,
    0.209672729864, 0.239391696140, 0.260391981596, 0.258372922419,
    0.233650970948, 0.300428610560, 0.249552085257, 0.267482249584,
    0.256853962235, 0.282685630319, 0.282615014659, 0.351732102345,
    0.291203671067, 0.281277084553, 0.350881130052, 0.422158734420,
    0.324582251677, 0.400142309418, 0.440700066462, 0.393725979250,
    0.446825159017, 0.460220364161, 0.396313522293, 0.412724856513,
};

static constexpr double kXtxMoeBaseMib = 20215.3;
static constexpr double kXtxCapMib = 22700.0;
static constexpr double kPro7CapMib = 2701.8;

// =============================================================================
// Pillar 1: V23-C Exact Integer-Lattice HNF / SNF Verifier over Z
// =============================================================================
static void test_v23c_hnf_snf() {
    std::printf("=== PILLAR 1: V23-C Exact HNF/SNF gfx1100 Lattice Verifier ===\n");
    w148d::SplitMix64 rng(0x23C010800004ULL);

    // 1. Overflow guard checks & >2^100 exact big-int Bareiss/SNF proof.
    w148d::i128 tmp = 0;
    check(!w148d::checked_mul_i128(w148d::i128_max(), 2, tmp), "checked_mul_i128 catches overflow");
    check(!w148d::checked_add_i128(w148d::i128_max(), 1, tmp), "checked_add_i128 catches overflow");
    check(!w148d::checked_sub_i128(w148d::i128_min(), 1, tmp), "checked_sub_i128 catches underflow");
    check(!w148d::checked_neg_i128(w148d::i128_min(), tmp), "checked_neg_i128 catches INT128_MIN");
    check(!w148d::checked_floor_div_i128(w148d::i128_min(), -1, tmp),
          "checked_floor_div_i128 catches MIN/-1");
    check(w148d::checked_floor_div_i128(-1, 3, tmp) && tmp == -1, "floor_div(-1, 3) == -1");
    check(w148d::checked_floor_div_i128(-6, 3, tmp) && tmp == -2, "floor_div(-6, 3) == -2");

    // >2^100 exact diagonal determinant and SNF test (2^51 * 2^52 = 2^103).
    const w148d::i128 p51 = (static_cast<w148d::i128>(1) << 51) + 5;
    const w148d::i128 p52 = (static_cast<w148d::i128>(1) << 52) + 7;
    const w148d::IntMatrix big_a = w148d::IntMatrix::from_2x2(p51, 0, 0, p52);
    w148d::i128 big_det = 0;
    check(w148d::det_bareiss_exact(big_a, big_det), "big >2^100 det succeeded");
    check(big_det == p51 * p52, "big >2^100 det exact match");
    const auto big_snf = w148d::smith_normal_form_exact(big_a);
    check(big_snf.ok && big_snf.rank == 2, "big >2^100 SNF ok");
    check(w148d::abs_u128(big_det) ==
              w148d::abs_u128(big_snf.inv_factors[0]) * w148d::abs_u128(big_snf.inv_factors[1]),
          "big >2^100 |det| == prod(s_i)");
    const auto big_cert = w148d::certify_gfx1100_tile_lattice(big_a);
    check(big_cert.ok && big_cert.joint_zero_conflict,
          "big >2^100 coprime-96 diag certified 1-way on LDS & GDDR6");

    // Overflow fail-closed matrix test.
    const w148d::IntMatrix ovf_m = w148d::IntMatrix::from_2x2(
        w148d::i128_max() / 2, w148d::i128_max() / 3,
        w148d::i128_max() / 5, w148d::i128_max() / 7);
    check(!w148d::det_bareiss_exact(ovf_m, big_det), "overflowing Bareiss det fails closed");

    // 2. 40 diverse integer matrices (2x2 .. 5x5, square & rectangular).
    std::vector<w148d::IntMatrix> mats;
    mats.push_back(w148d::IntMatrix::from_initializer({{1, 0}, {0, 1}}));
    mats.push_back(w148d::IntMatrix::from_initializer({{16, 0}, {0, 16}}));
    mats.push_back(w148d::IntMatrix::from_initializer({{32, 8}, {8, 4}}));
    mats.push_back(w148d::IntMatrix::from_initializer({{1, 3}, {2, 7}}));
    mats.push_back(w148d::IntMatrix::from_initializer({{5, 12}, {2, 5}}));
    mats.push_back(w148d::IntMatrix::from_initializer({{6, 10, 15}, {2, 4, 6}, {10, 20, 30}}));
    mats.push_back(w148d::IntMatrix::from_initializer({{0, 0, 0}, {0, 0, 0}}));
    mats.push_back(w148d::IntMatrix::from_initializer(
        {{4, 8, 12, 16}, {2, 6, 10, 14}, {1, 3, 7, 11}}));
    mats.push_back(w148d::IntMatrix::from_initializer(
        {{12, -18, 6}, {-24, 36, -12}, {18, -27, 15}}));
    mats.push_back(w148d::IntMatrix::from_initializer(
        {{3, 5, 7, 11}, {2, 4, 6, 8}, {1, 1, 2, 3}, {5, 7, 9, 13}}));

    const std::array<std::pair<size_t, size_t>, 6> shapes = {
        std::pair<size_t, size_t>{2, 2}, {3, 3}, {3, 4}, {4, 3}, {4, 4}, {5, 5}};
    for (size_t idx = 0; idx < 30; ++idx) {
        const auto [m, n] = shapes[idx % shapes.size()];
        w148d::IntMatrix a = w148d::IntMatrix::zeros(m, n);
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < n; ++j) {
                a.at(i, j) = static_cast<w148d::i128>(rng.next_int(25)) - 12;
            }
        }
        mats.push_back(a);
    }
    check(mats.size() == 40u, "40 HNF/SNF test matrices constructed");

    size_t hnf_ok = 0, snf_ok = 0, unimod_ok = 0, div_ok = 0, det_ok = 0, sq_cnt = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& a : mats) {
        const size_t m = a.rows;
        const size_t n = a.cols;

        // HNF verification
        const auto hnf = w148d::hermite_normal_form_exact(a);
        check(hnf.ok, "HNF succeeded");
        w148d::IntMatrix ua{};
        check(w148d::mat_mul_exact(hnf.u, a, ua), "U*A exact mul succeeded");
        w148d::i128 det_uh = 0;
        check(w148d::det_bareiss_exact(hnf.u, det_uh), "det(U_hnf) exact");
        bool canon = (ua == hnf.h) && (w148d::abs_u128(det_uh) == 1u);
        for (size_t r = 0; r < hnf.rank; ++r) {
            const size_t c = hnf.pivot_cols[r];
            const w148d::i128 piv = hnf.h.at(r, c);
            if (piv <= 0) canon = false;
            for (size_t r2 = r + 1; r2 < m; ++r2) {
                if (hnf.h.at(r2, c) != 0) canon = false;
            }
            for (size_t r2 = 0; r2 < r; ++r2) {
                if (hnf.h.at(r2, c) < 0 || hnf.h.at(r2, c) >= piv) canon = false;
            }
        }
        if (canon) ++hnf_ok;

        // SNF verification
        const auto snf = w148d::smith_normal_form_exact(a);
        check(snf.ok, "SNF succeeded");
        w148d::IntMatrix us_a{}, uav{};
        check(w148d::mat_mul_exact(snf.u, a, us_a), "U_s * A exact");
        check(w148d::mat_mul_exact(us_a, snf.v, uav), "U_s * A * V_s exact");
        w148d::i128 det_us = 0, det_vs = 0;
        check(w148d::det_bareiss_exact(snf.u, det_us), "det(U_snf) exact");
        check(w148d::det_bareiss_exact(snf.v, det_vs), "det(V_snf) exact");

        bool is_diag = true;
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < n; ++j) {
                const w148d::i128 expected = (i == j && i < snf.rank) ? snf.inv_factors[i] : 0;
                if (snf.s.at(i, j) != expected) is_diag = false;
            }
        }
        if ((uav == snf.s) && is_diag) ++snf_ok;
        if (w148d::abs_u128(det_uh) == 1u &&
            w148d::abs_u128(det_us) == 1u &&
            w148d::abs_u128(det_vs) == 1u) {
            ++unimod_ok;
        }
        bool chain = true;
        for (size_t i = 0; i < snf.rank; ++i) {
            if (snf.inv_factors[i] <= 0) chain = false;
            if (i + 1 < snf.rank && (snf.inv_factors[i + 1] % snf.inv_factors[i] != 0)) {
                chain = false;
            }
        }
        if (chain) ++div_ok;
        if (m == n) {
            ++sq_cnt;
            w148d::i128 det_a = 0;
            check(w148d::det_bareiss_exact(a, det_a), "det(A) exact");
            w148d::u128 snf_det = (snf.rank == n) ? static_cast<w148d::u128>(1) : 0u;
            if (snf.rank == n) {
                for (size_t i = 0; i < n; ++i) {
                    snf_det *= w148d::abs_u128(snf.inv_factors[i]);
                }
            }
            if (w148d::abs_u128(det_a) == snf_det) ++det_ok;
        }
    }
    const double v40_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  40-matrix HNF/SNF: hnf=%zu/40 snf=%zu/40 unimod=%zu/40 chain=%zu/40 det=%zu/%zu (%.3f ms)\n",
                hnf_ok, snf_ok, unimod_ok, div_ok, det_ok, sq_cnt, v40_ms);
    check(hnf_ok == 40u && snf_ok == 40u && unimod_ok == 40u && div_ok == 40u && det_ok == sq_cnt,
          "40/40 HNF/SNF/unimodular/chain/det exact");

    // 8x8 maximum-dimension smoke test (diagonally dominant with small entries).
    w148d::IntMatrix m8 = w148d::IntMatrix::identity(8);
    for (size_t i = 0; i < 8; ++i) {
        m8.at(i, i) = static_cast<w148d::i128>(i % 2 == 0 ? 5 : 7);
        if (i + 1 < 8) m8.at(i, i + 1) = 1;
    }
    const auto cert8 = w148d::certify_gfx1100_tile_lattice(m8);
    check(cert8.ok && cert8.is_square_full_rank && cert8.joint_zero_conflict,
          "8x8 coprime-96 upper-triangular matrix certified joint zero-conflict");

    // 3. 30-Tile EXL3/WMMA/BW16/GDP-H3 Catalog verified vs brute-force (A*x) mod M.
    struct TileCase {
        std::string name;
        std::string family;
        w148d::IntMatrix mat;
    };
    std::vector<TileCase> tiles = {
        {"EXL3_UNPADDED_STRIDE16", "EXL3", w148d::IntMatrix::from_2x2(16, 0, 0, 1)},
        {"WMMA_UNPADDED_STRIDE32", "WMMA", w148d::IntMatrix::from_2x2(32, 0, 0, 1)},
        {"GDP_H3_POWER2_8X4", "GDP-H3", w148d::IntMatrix::from_2x2(8, 0, 0, 4)},
        {"BW16_NAIVE_STRIDE4", "BW16", w148d::IntMatrix::from_2x2(4, 0, 0, 2)},
        {"EXL3_PAD1_ODD3_GDDR_TRAP", "EXL3", w148d::IntMatrix::from_2x2(3, 0, 0, 1)},
        {"WMMA_STRIDE9_GDDR_TRAP", "WMMA", w148d::IntMatrix::from_2x2(9, 0, 0, 1)},
        {"BW16_SHEAR_EVEN_DET", "BW16", w148d::IntMatrix::from_2x2(2, 1, 4, 4)},
        {"GDP_H3_PAD1_UNIMOD", "GDP-H3", w148d::IntMatrix::from_2x2(1, 1, 0, 1)},
        {"EXL3_SWIZZLE_XOR_PROXY", "EXL3", w148d::IntMatrix::from_2x2(1, 3, 2, 7)},
        {"WMMA_PAD5_COPRIME96", "WMMA", w148d::IntMatrix::from_2x2(5, 0, 0, 7)},
        {"BW16_RM14_SWIZZLE", "BW16", w148d::IntMatrix::from_2x2(1, 5, 2, 11)},
        {"GDP_H3_SKEW_COPRIME96", "GDP-H3", w148d::IntMatrix::from_2x2(5, 6, 4, 5)},
    };
    const std::array<const char*, 4> families = {"EXL3", "WMMA", "BW16", "GDP-H3"};
    for (int k = 0; k < 18; ++k) {
        const char* fam = families[static_cast<size_t>(k) % 4];
        if (k % 3 == 0) {
            const w148d::i128 p2 = static_cast<w148d::i128>(1) << (1 + (k % 4));
            tiles.push_back({std::string(fam) + "_SYN_POW2_" + std::to_string(k), fam,
                             w148d::IntMatrix::from_2x2(p2, 2 * (k % 3), 0, 1 + 2 * (k % 2))});
        } else if (k % 3 == 1) {
            tiles.push_back({std::string(fam) + "_SYN_MOD3_" + std::to_string(k), fam,
                             w148d::IntMatrix::from_2x2(3, 2 * (k % 2), 0, 5)});
        } else {
            const w148d::i128 a = 1 + (k % 5);
            const w148d::i128 b = 1 + ((k + 2) % 5);
            tiles.push_back({std::string(fam) + "_SYN_UNIMOD_" + std::to_string(k), fam,
                             w148d::IntMatrix::from_2x2(1 + a * b, a, b, 1)});
        }
    }
    check(tiles.size() == 30u, "exact 30-tile catalog built");

    size_t lds_mismatch = 0, gddr_mismatch = 0, w32_1d_mismatch = 0;
    for (size_t i = 0; i < tiles.size(); ++i) {
        const auto& tc = tiles[i];
        const auto cert = w148d::certify_gfx1100_tile_lattice(tc.mat);
        check(cert.ok, "tile certification ok");

        uint32_t emp_lds = 0, occ_lds = 0, emp_gddr = 0, occ_gddr = 0;
        bool uni_lds = false, uni_gddr = false;
        check(w148d::empirical_lattice_multiplicity_2d(tc.mat, 32u, emp_lds, occ_lds, uni_lds) && uni_lds,
              "empirical LDS32 uniform cosets");
        check(w148d::empirical_lattice_multiplicity_2d(tc.mat, 24u, emp_gddr, occ_gddr, uni_gddr) && uni_gddr,
              "empirical GDDR24 uniform cosets");

        if (cert.snf_lds32_mult != emp_lds) ++lds_mismatch;
        if (cert.snf_gddr24_mult != emp_gddr) ++gddr_mismatch;

        const w148d::u128 snf_1d = w148d::gcd_u128(w148d::abs_u128(tc.mat.at(0, 0)), 32u);
        const uint32_t emp_1d = w148d::empirical_wave32_1d_conflicts(tc.mat.at(0, 0), 32u);
        if (snf_1d != emp_1d) ++w32_1d_mismatch;

        // Spot-check key headline tiles.
        if (tc.name == "EXL3_UNPADDED_STRIDE16") {
            check(cert.snf_lds32_mult == 16u && cert.snf_gddr24_mult == 8u &&
                      cert.verdict == w148d::LatticeVerdict::kKillPower2BankAlias,
                  "EXL3 stride-16 caught as 16-way LDS / 8-way GDDR6 KILL");
        } else if (tc.name == "WMMA_UNPADDED_STRIDE32") {
            check(cert.snf_lds32_mult == 32u && cert.snf_gddr24_mult == 8u &&
                      cert.verdict == w148d::LatticeVerdict::kKillPower2BankAlias,
                  "WMMA stride-32 caught as 32-way LDS / 8-way GDDR6 KILL");
        } else if (tc.name == "GDP_H3_POWER2_8X4") {
            check(cert.snf_lds32_mult == 32u && cert.snf_gddr24_mult == 32u &&
                      cert.verdict == w148d::LatticeVerdict::kKillPower2BankAlias,
                  "GDP-H3 8x4 caught as 32-way LDS / 32-way GDDR6 KILL");
        } else if (tc.name == "EXL3_PAD1_ODD3_GDDR_TRAP") {
            check(cert.lds32_zero_conflict && !cert.gddr24_zero_conflict &&
                      cert.snf_lds32_mult == 1u && cert.snf_gddr24_mult == 3u &&
                      cert.verdict == w148d::LatticeVerdict::kWarnGddr24ChannelAlias,
                  "EXL3 odd-3 trap passes LDS 1-way yet fails GDDR6 3-way");
        } else if (tc.name == "EXL3_SWIZZLE_XOR_PROXY") {
            check(cert.abs_det == 1u && cert.joint_zero_conflict &&
                      cert.verdict == w148d::LatticeVerdict::kGoZeroConflictCert,
                  "EXL3 unimodular XOR proxy certified 1-way on both");
        } else if (tc.name == "WMMA_PAD5_COPRIME96") {
            check(cert.abs_det == 35u && cert.gcd_det_96 == 1u && cert.joint_zero_conflict &&
                      cert.verdict == w148d::LatticeVerdict::kGoZeroConflictCert,
                  "WMMA coprime-96 [[5,0],[0,7]] certified 1-way on both");
        }

        if (i < 12u) {
            std::printf("  %-25s det=%-3s SNF=[%s,%s] LDS=%u/%u GDDR=%u/%u %s\n",
                        tc.name.c_str(),
                        w148d::u128_to_string(cert.abs_det).c_str(),
                        w148d::i128_to_string(cert.inv_factors[0]).c_str(),
                        w148d::i128_to_string(cert.inv_factors[1]).c_str(),
                        static_cast<unsigned>(cert.snf_lds32_mult), emp_lds,
                        static_cast<unsigned>(cert.snf_gddr24_mult), emp_gddr,
                        w148d::lattice_verdict_name(cert.verdict));
        }
    }
    check(lds_mismatch == 0u && gddr_mismatch == 0u && w32_1d_mismatch == 0u,
          "0/30 LDS32, 0/30 GDDR24, and 0/30 Wave32 1D mismatches");

    // Benchmark pure SNF certification latency per tile (excluding brute-force empirical sim).
    constexpr size_t kReps = 500u;
    volatile uint64_t sink = 0;
    const auto tb0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < kReps; ++r) {
        for (const auto& tc : tiles) {
            const auto cert = w148d::certify_gfx1100_tile_lattice(tc.mat);
            sink += static_cast<uint64_t>(cert.snf_lds32_mult + cert.snf_gddr24_mult);
        }
    }
    const double us_per_tile =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tb0).count() /
        static_cast<double>(kReps * tiles.size());
    (void)sink;
    std::printf("  30-tile mismatches: LDS=0/30 GDDR=0/30 Wave32_1D=0/30 | latency=%.4f us/tile (< 5.0 us)\n",
                us_per_tile);
    check(us_per_tile < 5.0, "SNF certification < 5.0 us/tile");
}

// =============================================================================
// Pillar 2: V23-B1 Exact Edmonds Weighted Matroid-Intersection Co-Scheduler
// =============================================================================
static void test_v23b1_edmonds_matroid() {
    std::printf("=== PILLAR 2: V23-B1 Exact Edmonds Weighted Matroid-Intersection ===\n");
    w148d::SplitMix64 rng(0x23B110800002ULL);

    // 1. Exhaustive brute-force oracle on 25 instances (15 Transversal + 10 Graphic, E=14..16).
    size_t oracle_mismatches = 0;
    double max_greedy_gap_pct = 0.0;
    double sum_greedy_gap_pct = 0.0;
    for (size_t inst = 0; inst < 25u; ++inst) {
        const size_t n = 14u + (inst % 3u);
        const size_t n_groups = 4u + (inst % 3u);
        std::vector<size_t> groups(n);
        std::vector<size_t> caps(n_groups);
        for (size_t i = 0; i < n; ++i) groups[i] = static_cast<size_t>(rng.next_int(n_groups));
        for (size_t g = 0; g < n_groups; ++g) caps[g] = 1u + static_cast<size_t>(rng.next_int(2));
        w148d::PartitionMatroid m1(groups, caps);

        std::vector<double> weights(n);
        for (size_t i = 0; i < n; ++i) {
            weights[i] = std::round(rng.next_uniform(5.0, 45.0) * 1000.0) / 1000.0;
        }

        double w_ed = 0.0, w_bf = 0.0, w_gr = 0.0;
        if (inst < 15u) {
            const size_t n_right = 4u + (inst % 3u);
            std::vector<std::vector<size_t>> adj(n);
            for (size_t i = 0; i < n; ++i) {
                const size_t deg = 1u + static_cast<size_t>(rng.next_int(2));
                const size_t r0 = static_cast<size_t>(rng.next_int(n_right));
                adj[i].push_back(r0);
                if (deg == 2u) {
                    const size_t r1 =
                        (r0 + 1u + static_cast<size_t>(rng.next_int(n_right - 1u))) % n_right;
                    if (r1 != r0) adj[i].push_back(r1);
                    std::sort(adj[i].begin(), adj[i].end());
                }
            }
            w148d::TransversalMatroid m2(adj, n_right);
            const auto ed = w148d::edmonds_weighted_matroid_intersection(n, weights, m1, m2);
            const auto bf = w148d::brute_force_matroid_intersection(n, weights, m1, m2);
            const auto gr = w148d::greedy_matroid_intersection(n, weights, m1, m2);
            check(ed.ok && bf.ok && gr.ok, "transversal instance valid");
            w_ed = ed.weight;
            w_bf = bf.weight;
            w_gr = gr.weight;
        } else {
            const size_t n_v = 6u + (inst % 2u);
            std::vector<std::pair<size_t, size_t>> edges(n);
            for (size_t i = 0; i < n; ++i) {
                const size_t u = static_cast<size_t>(rng.next_int(n_v));
                const size_t v =
                    (u + 1u + static_cast<size_t>(rng.next_int(n_v - 1u))) % n_v;
                edges[i] = {u, v};
            }
            w148d::GraphicMatroid m2(edges, n_v);
            const auto ed = w148d::edmonds_weighted_matroid_intersection(n, weights, m1, m2);
            const auto bf = w148d::brute_force_matroid_intersection(n, weights, m1, m2);
            const auto gr = w148d::greedy_matroid_intersection(n, weights, m1, m2);
            check(ed.ok && bf.ok && gr.ok, "graphic instance valid");
            w_ed = ed.weight;
            w_bf = bf.weight;
            w_gr = gr.weight;
        }
        if (std::abs(w_ed - w_bf) > 1e-9) ++oracle_mismatches;
        const double gap_pct = 100.0 * (w_bf - w_gr) / std::max(w_bf, 1e-12);
        max_greedy_gap_pct = std::max(max_greedy_gap_pct, gap_pct);
        sum_greedy_gap_pct += gap_pct;
    }
    check(oracle_mismatches == 0u, "0/25 brute-force mismatches (15 transversal + 10 graphic)");
    std::printf("  Oracle 25/25: mismatches=%zu/25 | random greedy gap mean=%.2f%% max=%.2f%%\n",
                oracle_mismatches, sum_greedy_gap_pct / 25.0, max_greedy_gap_pct);

    // 2. 12 structured contention traps (E = 15): Edmonds beats Greedy by >= 20%!
    double trap_min = 1e9, trap_max = 0.0, trap_sum = 0.0;
    for (size_t t_idx = 0; t_idx < 12u; ++t_idx) {
        constexpr size_t n_g = 5u;
        constexpr size_t n_t = 3u * n_g;
        std::vector<size_t> groups_t;
        std::vector<size_t> caps_t(2u * n_g, 1u);
        std::vector<std::vector<size_t>> adj_t;
        std::vector<double> weights_t;
        for (size_t g = 0; g < n_g; ++g) {
            const double w_base = 20.0 + 3.0 * static_cast<double>((t_idx + g) % 5u);
            const double w_hog = std::round(w_base * (1.00 + 0.01 * rng.next_float()) * 1000.0) / 1000.0;
            const double w_a = std::round(w_base * (0.64 + 0.08 * rng.next_float()) * 1000.0) / 1000.0;
            const double w_b = std::round(w_base * (0.62 + 0.08 * rng.next_float()) * 1000.0) / 1000.0;
            groups_t.push_back(2u * g);
            adj_t.push_back({2u * g});
            weights_t.push_back(w_hog);
            groups_t.push_back(2u * g);
            adj_t.push_back({2u * g + 1u});
            weights_t.push_back(w_a);
            groups_t.push_back(2u * g + 1u);
            adj_t.push_back({2u * g});
            weights_t.push_back(w_b);
        }
        w148d::PartitionMatroid m1_t(groups_t, caps_t);
        w148d::TransversalMatroid m2_t(adj_t, 2u * n_g);
        const auto ed_t = w148d::edmonds_weighted_matroid_intersection(n_t, weights_t, m1_t, m2_t);
        const auto bf_t = w148d::brute_force_matroid_intersection(n_t, weights_t, m1_t, m2_t);
        const auto gr_t = w148d::greedy_matroid_intersection(n_t, weights_t, m1_t, m2_t);
        check(ed_t.ok && std::abs(ed_t.weight - bf_t.weight) < 1e-9, "trap matches brute-force OPT");
        const double gain_pct = 100.0 * (ed_t.weight - gr_t.weight) / std::max(gr_t.weight, 1e-12);
        const double loss_pct = 100.0 * (ed_t.weight - gr_t.weight) / std::max(ed_t.weight, 1e-12);
        check(gain_pct >= 20.0, "trap Edmonds beats Greedy by >= 20%");
        trap_min = std::min(trap_min, loss_pct);
        trap_max = std::max(trap_max, loss_pct);
        trap_sum += loss_pct;
    }
    std::printf("  12 Contention traps: greedy loss min=%.2f%% mean=%.2f%% max=%.2f%%\n",
                trap_min, trap_sum / 12.0, trap_max);

    // 3. Full E = 48 Real-Silicon 12W Dual-GPU Co-Scheduler Benchmark.
    constexpr size_t E48 = 48u;
    std::vector<size_t> caps48 = {
        1, 1, 1, 1, 1, 1, 1, 1,  // 0..7  XTX primary (<=8)
        2, 2, 2,                 // 8..10 XTX aux (<=6 -> 14*170=2,380 MiB)
        1, 1, 1, 1,              // 11..14 Pro-VII primary (<=4)
        2, 2, 2, 2, 2,           // 15..19 Pro-VII aux (<=10 -> 14*190=2,660 MiB)
    };
    const std::array<size_t, 12> primary_list = {0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14};
    const std::array<size_t, 12> alt_list = {8, 8, 9, 9, 10, 10, 15, 15, 16, 16, 17, 17};
    std::vector<size_t> groups48;
    std::vector<std::vector<size_t>> adj48;
    std::vector<double> weights48;

    for (size_t g = 0; g < 12u; ++g) {
        const double lh = k12WLayerTop32Ratio[(g * 2u) % 28u];
        const double base_val = 42.0 + 90.0 * lh + 4.0 * static_cast<double>(g % 4u);
        const size_t bp = primary_list[g];
        const size_t ba = alt_list[g];
        const size_t rs = g * 2u;
        const size_t ra = g * 2u + 1u;
        groups48.push_back(bp);
        adj48.push_back({rs});
        weights48.push_back(std::round(base_val * 1.00 * 1000.0) / 1000.0);
        groups48.push_back(bp);
        adj48.push_back({ra});
        weights48.push_back(std::round(base_val * 0.68 * 1000.0) / 1000.0);
        groups48.push_back(ba);
        adj48.push_back({rs});
        weights48.push_back(std::round(base_val * 0.66 * 1000.0) / 1000.0);
    }
    for (size_t k = 0; k < 12u; ++k) {
        const double lh = k12WLayerTop32Ratio[(k * 2u + 1u) % 28u];
        const size_t b_id = 18u + (k % 2u);
        const size_t c1 = 24u + (k % 4u);
        const size_t c2 = (k * 2u + 1u) % 24u;
        std::vector<size_t> slots = {c1, c2};
        std::sort(slots.begin(), slots.end());
        slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
        groups48.push_back(b_id);
        adj48.push_back(std::move(slots));
        weights48.push_back(std::round((28.0 + 55.0 * lh + 3.0 * rng.next_float()) * 1000.0) / 1000.0);
    }

    w148d::PartitionMatroid m1_48(groups48, caps48);
    w148d::TransversalMatroid m2_48(adj48, 28u);

    // Warm-up + median/best latency measurement.
    auto ed48 = w148d::edmonds_weighted_matroid_intersection(E48, weights48, m1_48, m2_48);
    constexpr size_t kBenchReps = 50u;
    const auto te0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < kBenchReps; ++r) {
        ed48 = w148d::edmonds_weighted_matroid_intersection(E48, weights48, m1_48, m2_48);
    }
    const double ed48_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - te0).count() /
        static_cast<double>(kBenchReps);
    const auto gr48 = w148d::greedy_matroid_intersection(E48, weights48, m1_48, m2_48);

    size_t xtx_slots = 0, pro7_slots = 0;
    for (size_t e : ed48.selected) {
        if (groups48[e] < 11u) {
            ++xtx_slots;
        } else {
            ++pro7_slots;
        }
    }
    const double xtx_mib = kXtxMoeBaseMib + static_cast<double>(xtx_slots) * 170.0;
    const double pro7_mib = static_cast<double>(pro7_slots) * 190.0;
    const double gain_vs_greedy_pct = 100.0 * (ed48.weight - gr48.weight) / std::max(gr48.weight, 1e-12);
    const double greedy_loss_pct = 100.0 * (ed48.weight - gr48.weight) / std::max(ed48.weight, 1e-12);

    std::printf("  E=48 Dual-GPU: Edmonds=%zu blocks (%.3f) vs Greedy=%zu blocks (%.3f) | +%.2f%% vs Greedy (loss=%.2f%%) | XTX=%.1f/%.1f MiB Pro7=%.1f/%.1f MiB | %.2f us (< 500 us)\n",
                ed48.selected.size(), ed48.weight,
                gr48.selected.size(), gr48.weight,
                gain_vs_greedy_pct, greedy_loss_pct,
                xtx_mib, kXtxCapMib, pro7_mib, kPro7CapMib, ed48_us);

    check(ed48.ok && ed48.valid_m1 && ed48.valid_m2, "E=48 Edmonds valid in M1 & M2");
    check(xtx_mib <= kXtxCapMib && pro7_mib <= kPro7CapMib, "E=48 zero VRAM cap breaches");
    check(gain_vs_greedy_pct >= 20.0 && greedy_loss_pct >= 20.0,
          "E=48 Edmonds beats Greedy by >= 20%");
    check(ed48_us < 500.0, "E=48 Edmonds runtime < 500 us");
}

// =============================================================================
// Pillar 3: V23-B2 Exact Continuous Lovasz-Extension Submodular Cache + SFM
// =============================================================================
static void test_v23b2_lovasz_and_sfm() {
    std::printf("=== PILLAR 3: V23-B2 Continuous Lovasz Submodular Cache & SFM ===\n");
    w148d::SplitMix64 rng(0x23B210800003ULL);

    constexpr size_t n_cov = 20u;
    constexpr size_t n_layers = 28u;
    constexpr size_t n_demands = n_layers * 4u;

    double mean_lt = 0.0;
    for (double lt : k12WLayerTotals) mean_lt += lt;
    mean_lt /= static_cast<double>(n_layers);

    std::vector<double> demand_w(n_demands, 0.0);
    for (size_t l = 0; l < n_layers; ++l) {
        const double lw = k12WLayerTotals[l] / mean_lt;
        demand_w[l * 4u + 0u] = lw * (l < 10u ? 1.4 : 0.7);
        demand_w[l * 4u + 1u] = lw * ((l >= 8u && l < 20u) ? 1.4 : 0.7);
        demand_w[l * 4u + 2u] = lw * (l >= 18u ? 1.4 : 0.7);
        demand_w[l * 4u + 3u] = lw * ((l % 2u == 0u) ? 1.15 : 0.85);
    }

    std::vector<double> bundle_cov(n_cov * n_demands, 0.0);
    for (size_t e = 0; e < n_cov; ++e) {
        size_t base_l = 0, span = 0, s0 = 0, s1 = 0;
        double strength = 0.0;
        if (e < 6u) {
            base_l = 0;
            span = 10;
            s0 = 0;
            s1 = 1;
            strength = 1.15 - 0.04 * static_cast<double>(e);
        } else {
            const size_t band = (e - 6u) % 7u;
            base_l = band * 4u;
            span = 5;
            s0 = (e - 6u) % 4u;
            s1 = (s0 + 1u) % 4u;
            strength = 0.92 - 0.015 * static_cast<double>(e - 6u);
        }
        const size_t end_l = std::min(n_layers, base_l + span);
        for (size_t l = base_l; l < end_l; ++l) {
            const double top32_r = k12WLayerTop32Ratio[l];
            const double val = strength * (0.65 + 1.1 * top32_r);
            bundle_cov[e * n_demands + l * 4u + s0] = val;
            bundle_cov[e * n_demands + l * 4u + s1] = val;
        }
    }

    w148d::WeightedCoverageSubmodular f_cov(n_cov, demand_w, bundle_cov);

    // 1. Submodularity check: 300 random A <= B pairs.
    size_t submod_viol = 0;
    for (size_t t = 0; t < 300u; ++t) {
        std::vector<size_t> a, b, rem;
        for (size_t i = 0; i < n_cov; ++i) {
            const double u = rng.next_float();
            if (u < 0.25) {
                a.push_back(i);
                b.push_back(i);
            } else if (rng.next_float() < 0.35) {
                b.push_back(i);
            } else {
                rem.push_back(i);
            }
        }
        if (rem.empty()) continue;
        const size_t e = rem[static_cast<size_t>(rng.next_int(rem.size()))];
        const double fa = f_cov(a);
        const double fb = f_cov(b);
        a.push_back(e);
        b.push_back(e);
        const double ma = f_cov(a) - fa;
        const double mb = f_cov(b) - fb;
        if (ma < mb - 1e-12) ++submod_viol;
    }
    check(submod_viol == 0u, "0/300 submodularity violations on f_cov");

    // 2. Hypercube exact extension error |f_L(1_S) - f(S)| == 0.0.
    double ext_max_err = 0.0;
    for (size_t t = 0; t < 40u; ++t) {
        std::vector<size_t> s;
        std::vector<double> x(n_cov, 0.0);
        for (size_t i = 0; i < n_cov; ++i) {
            if (rng.next_float() < 0.45) {
                s.push_back(i);
                x[i] = 1.0;
            }
        }
        const auto lv = w148d::lovasz_extension_and_subgrad(f_cov, x, false);
        const double err = std::abs(lv.value - f_cov(s));
        ext_max_err = std::max(ext_max_err, err);
    }
    check(ext_max_err == 0.0 || ext_max_err < 1e-15, "exact hypercube Lovasz extension error");

    // 3. Jensen convexity: 0/80 violations on f_cov vs 40/40 violations on supermodular |S|^2.
    size_t convex_viol = 0;
    for (size_t t = 0; t < 80u; ++t) {
        std::vector<double> x(n_cov), y(n_cov), z(n_cov);
        const double lam = rng.next_uniform(0.1, 0.9);
        for (size_t i = 0; i < n_cov; ++i) {
            x[i] = rng.next_float();
            y[i] = rng.next_float();
            z[i] = lam * x[i] + (1.0 - lam) * y[i];
        }
        const double fx = w148d::lovasz_extension_and_subgrad(f_cov, x, false).value;
        const double fy = w148d::lovasz_extension_and_subgrad(f_cov, y, false).value;
        const double fz = w148d::lovasz_extension_and_subgrad(f_cov, z, false).value;
        if (fz > lam * fx + (1.0 - lam) * fy + 1e-11) ++convex_viol;
    }
    check(convex_viol == 0u, "0/80 Jensen convexity violations on f_cov");

    auto f_sup = [](const std::vector<size_t>& s) -> double {
        const double n = static_cast<double>(s.size());
        return n * n;
    };
    size_t sup_viol = 0;
    for (size_t t = 0; t < 40u; ++t) {
        std::vector<double> x(8u), y(8u), z(8u);
        for (size_t i = 0; i < 8u; ++i) {
            x[i] = rng.next_float();
            y[i] = rng.next_float();
            z[i] = 0.5 * (x[i] + y[i]);
        }
        const double fx = w148d::lovasz_extension_and_subgrad(f_sup, x, false).value;
        const double fy = w148d::lovasz_extension_and_subgrad(f_sup, y, false).value;
        const double fz = w148d::lovasz_extension_and_subgrad(f_sup, z, false).value;
        if (fz > 0.5 * (fx + fy) + 1e-9) ++sup_viol;
    }
    check(sup_viol == 40u, "40/40 Jensen convexity violations detected on supermodular |S|^2");

    // 4. Cardinality-constrained B=4 maximization (K=6 of 20) vs naive modular Top-K.
    const auto gr_res = w148d::submodular_greedy_topk(f_cov, n_cov, 6u);
    const auto mod_res = w148d::modular_naive_topk(f_cov, n_cov, 6u);
    const double gain_pct =
        100.0 * (gr_res.value - mod_res.value) / std::max(mod_res.value, 1e-12);
    check(gain_pct >= 60.0, "submodular greedy beats naive modular Top-K by >= 60%");

    // Exact C(14, 5) = 2,002 brute-force OPT check for Nemhauser (1 - 1/e) bound.
    constexpr size_t n_sub = 14u;
    constexpr size_t k_sub = 5u;
    const auto g_sub = w148d::submodular_greedy_topk(f_cov, n_sub, k_sub);
    double opt_sub_val = 0.0;
    std::vector<size_t> chosen;
    auto comb_dfs = [&](auto& self, size_t start) -> void {
        if (chosen.size() == k_sub) {
            opt_sub_val = std::max(opt_sub_val, f_cov(chosen));
            return;
        }
        const size_t need = k_sub - chosen.size();
        for (size_t i = start; i + need <= n_sub; ++i) {
            chosen.push_back(i);
            self(self, i + 1u);
            chosen.pop_back();
        }
    };
    comb_dfs(comb_dfs, 0u);
    const double ratio = g_sub.value / std::max(opt_sub_val, 1e-12);
    const double bound = 1.0 - std::exp(-1.0);
    check(ratio >= bound - 1e-12, "submodular greedy achieves >= (1 - 1/e) of exact C(14,5) OPT");

    // 5. Exact SFM (n=12, co-activation cut + tier net cost) vs all 2^12 = 4,096 subsets.
    constexpr size_t n_sfm = 12u;
    std::array<std::array<double, n_sfm>, n_sfm> cut_w{};
    for (size_t i = 0; i < n_sfm; ++i) {
        for (size_t j = i + 1; j < n_sfm; ++j) {
            if ((j - i) <= 2u || ((i + j) % 5u == 0u)) {
                const double w = std::round((0.8 + 1.8 * rng.next_float()) * 100.0) / 100.0;
                cut_w[i][j] = w;
                cut_w[j][i] = w;
            }
        }
    }
    std::array<double, n_sfm> mod_cost{};
    for (size_t i = 0; i < n_sfm; ++i) {
        mod_cost[i] =
            std::round((-11.5 + 1.95 * static_cast<double>(i) + rng.next_uniform(-1.0, 1.0)) * 100.0) /
            100.0;
    }
    auto h_sfm = [&](const std::vector<size_t>& s) -> double {
        std::array<uint8_t, n_sfm> in_s{};
        double val = 0.0;
        for (size_t e : s) {
            in_s[e] = 1u;
            val += mod_cost[e];
        }
        for (size_t i = 0; i < n_sfm; ++i) {
            if (!in_s[i]) continue;
            for (size_t j = 0; j < n_sfm; ++j) {
                if (!in_s[j]) val += cut_w[i][j];
            }
        }
        return val;
    };

    double sfm_exact = 1e300;
    std::vector<size_t> sfm_exact_set;
    std::vector<size_t> tmp_s;
    for (uint32_t mask = 0; mask < (1u << n_sfm); ++mask) {
        tmp_s.clear();
        for (size_t i = 0; i < n_sfm; ++i) {
            if ((mask >> i) & 1u) tmp_s.push_back(i);
        }
        const double v = h_sfm(tmp_s);
        if (v < sfm_exact - 1e-12) {
            sfm_exact = v;
            sfm_exact_set = tmp_s;
        }
    }

    const auto sfm_res = w148d::exact_sfm_lovasz_subgrad(h_sfm, n_sfm, 600u, 1.5);
    check(std::abs(sfm_res.best_val - sfm_exact) < 1e-9,
          "Lovasz projected-subgradient SFM matches exact 4,096-subset global optimum");

    std::printf("  submod=%zu/300 ext_err=%.3e convex=%zu/80 sup_ctrl=%zu/40\n",
                submod_viol, ext_max_err, convex_viol, sup_viol);
    std::printf("  B=4 K=6/20: greedy=%.3f vs modular=%.3f (+%.2f%%) | C(14,5) ratio=%.4f (>=%.4f)\n",
                gr_res.value, mod_res.value, gain_pct, ratio, bound);
    std::printf("  SFM n=12: lovasz=%.3f (cont=%.3f) vs brute=%.3f match=%s iters=%zu\n",
                sfm_res.best_val, sfm_res.cont_min, sfm_exact,
                (std::abs(sfm_res.best_val - sfm_exact) < 1e-9) ? "YES" : "NO",
                sfm_res.iterations);
}

// =============================================================================
// Settings Registry Verification (all 3 flags default OFF "0", 0 duplicates)
// =============================================================================
static void test_settings_registry() {
    std::printf("=== SETTINGS REGISTRY ===\n");
    const std::array<const char*, 3> flags = {
        "NEFON_SNF_LATTICE_CONFLICT_CERT",
        "NEFON_DUALGPU_EDMONDS_MATROID_SCHED",
        "NEFON_B4_LOVASZ_SUBMOD_CACHE",
    };
    const auto& reg = hf::settings::registry();
    std::unordered_map<std::string, int> counts;
    for (const auto& s : reg) {
        counts[s.name]++;
    }
    for (const char* name : flags) {
        const auto* spec = hf::settings::find_spec(name);
        check(spec != nullptr, "flag exists in settings_registry");
        check(spec != nullptr && std::string(spec->default_value) == "0",
              "flag default is \"0\" (OFF)");
        check(counts[name] == 1, "flag has no duplicate entry");
        std::printf("  %s default=%s count=%d\n", name, spec->default_value, counts[name]);
    }
}

int main() {
    test_v23c_hnf_snf();
    test_v23b1_edmonds_matroid();
    test_v23b2_lovasz_and_sfm();
    test_settings_registry();
    std::printf("PASS: test_w148_d_snf_matroid_lovasz_cpu (%d checks, 0 failures)\n", g_checks);
    return 0;
}
