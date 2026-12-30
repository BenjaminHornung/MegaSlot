// CPU-only unit test for W90-T2: V4 3x1 / 2x1 pair-local 96 MiB MALL cache-reuse policy.
// Verifies:
//   1. Exact Core v7++ / Core v7.5-S per-pair weight byte census across all 8 V4 pairs (< 96 MiB MALL).
//   2. NEFON_V4_PAIR_MALL_CACHE registered in settings_registry.hpp (Int, default "0", [0, 2]).
//   3. Exact nt_override policy resolution across ps=0..7, m=1..3, k_micro=1..3, mode=0/1/2,
//      M=1..18, all 4 M2FfnModes, LC-DMoE on/off, reuse_m1_topk on/off, ro_skip_kv on/off.
//   4. Mode 0 (default) == legacy (-1 everywhere, 100% bit-identical to 47b90ed).
//   5. Routed MoE 512E experts ALWAYS stay -1 (NT=1) across every combination.
//   6. Non-reused projections stay -1 when skipped on m>=2 (no wasted MALL occupancy).
//   7. Exact nefon_nontemporal_weight_loads(M, nt_override) mapping for M=1..17 vs M>17.
//   8. Heap-allocated scratch exercise under ASan/UBSan/LSan (0 leaks).

#include "kernel_contract.cuh"
#include "settings_registry.hpp"
#include "v4_pair_mall_policy.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

int g_checks = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

using hf::v4_pair_mall::V4PairFfnMode;
using hf::v4_pair_mall::V4PairMallFootprint;
using hf::v4_pair_mall::V4PairMallNtPolicy;
using hf::v4_pair_mall::compute_v4_pair_mall_footprint;
using hf::v4_pair_mall::kCoreV7PairWeights;
using hf::v4_pair_mall::kMallBytes;
using hf::v4_pair_mall::kNumV4Pairs;
using hf::v4_pair_mall::kPairDsaBlocks;
using hf::v4_pair_mall::kPairGdpBlocks;
using hf::v4_pair_mall::resolve_v4_pair_mall_policy;

void test_settings_registry() {
    namespace st = hf::settings;
    const auto* spec = st::find_spec("NEFON_V4_PAIR_MALL_CACHE");
    check(spec != nullptr, "NEFON_V4_PAIR_MALL_CACHE must be registered in settings_registry.hpp");
    if (spec != nullptr) {
        check(spec->type == st::Type::Int, "NEFON_V4_PAIR_MALL_CACHE must be Int");
        check(std::strcmp(spec->default_value, "0") == 0, "NEFON_V4_PAIR_MALL_CACHE default must be \"0\"");
        check(spec->has_range, "NEFON_V4_PAIR_MALL_CACHE must have explicit range");
        check(spec->min_value == 0.0 && spec->max_value == 2.0, "NEFON_V4_PAIR_MALL_CACHE range must be [0, 2]");
        check(!spec->reserved, "NEFON_V4_PAIR_MALL_CACHE must not be reserved");
    }
    const auto rep0 = st::validate({"NEFON_V4_PAIR_MALL_CACHE=0"});
    check(rep0.ok() && rep0.unknown.empty() && rep0.warnings.empty(), "mode 0 validates cleanly");
    const auto rep1 = st::validate({"NEFON_V4_PAIR_MALL_CACHE=1"});
    check(rep1.ok() && rep1.unknown.empty() && rep1.warnings.empty() && rep1.is_active("NEFON_V4_PAIR_MALL_CACHE"),
          "mode 1 validates cleanly");
    const auto rep2 = st::validate({"NEFON_V4_PAIR_MALL_CACHE=2"});
    check(rep2.ok() && rep2.unknown.empty() && rep2.warnings.empty() && rep2.is_active("NEFON_V4_PAIR_MALL_CACHE"),
          "mode 2 validates cleanly");
    const auto rep_oor = st::validate({"NEFON_V4_PAIR_MALL_CACHE=3"});
    check(rep_oor.ok() && rep_oor.warnings.size() == 1u, "mode 3 warns out-of-range");
    const auto rep_bad = st::validate({"NEFON_V4_PAIR_MALL_CACHE=abc"});
    check(!rep_bad.ok() && rep_bad.errors.size() == 1u, "non-int errors");
    std::printf("  [OK] settings_registry.hpp (Int, default=\"0\", [0,2], validate OK)\n");
}

void test_pair_weight_budget() {
    // Pair topology consistency across all 8 pairs.
    for (int ps = 0; ps < kNumV4Pairs; ++ps) {
        check(kPairDsaBlocks[static_cast<size_t>(ps)] == kPairGdpBlocks[static_cast<size_t>(ps)] + 1,
              "Each V4 pair must be adjacent (b, b+1)");
    }
    check(kMallBytes == (96ULL << 20), "MALL constant must be 96 MiB");
    check(kCoreV7PairWeights.b0_total() == 31475960ULL, "b0 total bytes mismatch");
    check(kCoreV7PairWeights.b1_dense_total() == 44972112ULL, "b1 dense total bytes mismatch");
    check(kCoreV7PairWeights.pair_dense_total() == 76448072ULL, "pair dense total bytes mismatch");

    // Verify exact footprint & > 20 MiB headroom across all modes (plus ~4.5 MiB live state/KV).
    constexpr size_t kEstLiveStateBytes = 5ULL << 20;
    const V4PairMallFootprint fp_full =
        compute_v4_pair_mall_footprint(V4PairFfnMode::Full, false, false, false);
    check(fp_full.reused_total_bytes == 76448072ULL, "Full reused bytes");
    check(fp_full.m1_cached_bytes == 76448072ULL, "Full m1 cached bytes");
    check(fp_full.m1_cached_bytes + kEstLiveStateBytes < kMallBytes, "Full + live state fits in 96 MiB MALL");
    check(fp_full.mall_headroom_bytes > (23ULL << 20), "Full headroom > 23 MiB");

    const V4PairMallFootprint fp_lc =
        compute_v4_pair_mall_footprint(V4PairFfnMode::SharedOnly, true, true, true);
    check(fp_lc.reused_total_bytes == 70892352ULL, "LC-DMoE reused bytes");
    check(fp_lc.m1_cached_bytes == 73264968ULL, "LC-DMoE m1 cached bytes (incl. fused wk/wv/idx_wk)");
    check(fp_lc.m1_cached_bytes + kEstLiveStateBytes < kMallBytes, "LC-DMoE + live state fits in 96 MiB MALL");
    check(fp_lc.mall_headroom_bytes > (26ULL << 20), "LC-DMoE headroom > 26 MiB");

    const V4PairMallFootprint fp_rr =
        compute_v4_pair_mall_footprint(V4PairFfnMode::ReuseRoutes, false, true, true);
    check(fp_rr.reused_total_bytes == 67746624ULL, "ReuseRoutes reused bytes");
    check(fp_rr.m1_cached_bytes == 70119240ULL, "ReuseRoutes m1 cached bytes");
    check(fp_rr.mall_headroom_bytes > (29ULL << 20), "ReuseRoutes headroom > 29 MiB");

    const V4PairMallFootprint fp_sh =
        compute_v4_pair_mall_footprint(V4PairFfnMode::SharedOnly, false, true, true);
    check(fp_sh.reused_total_bytes == 63012664ULL, "SharedOnly reused bytes");
    check(fp_sh.m1_cached_bytes == 65385280ULL, "SharedOnly m1 cached bytes");
    check(fp_sh.mall_headroom_bytes > (33ULL << 20), "SharedOnly headroom > 33 MiB");

    const V4PairMallFootprint fp_skip =
        compute_v4_pair_mall_footprint(V4PairFfnMode::Skip, false, true, true);
    check(fp_skip.reused_total_bytes == 47255344ULL, "Skip reused bytes");
    check(fp_skip.m1_cached_bytes == 49627960ULL, "Skip m1 cached bytes");
    check(fp_skip.mall_headroom_bytes > (48ULL << 20), "Skip headroom > 48 MiB");

    // Monotone ordering check.
    check(fp_skip.reused_total_bytes < fp_sh.reused_total_bytes, "Skip < SharedOnly");
    check(fp_sh.reused_total_bytes < fp_rr.reused_total_bytes, "SharedOnly < ReuseRoutes");
    check(fp_rr.reused_total_bytes < fp_lc.reused_total_bytes, "ReuseRoutes < LC-DMoE");
    check(fp_lc.reused_total_bytes < fp_full.reused_total_bytes, "LC-DMoE < Full");

    std::printf("  [OK] pair weight census (Full=%.3f MiB, LC-DMoE=%.3f MiB, SharedOnly=%.3f MiB, Skip=%.3f MiB)\n",
                double(fp_full.reused_total_bytes) / 1048576.0,
                double(fp_lc.reused_total_bytes) / 1048576.0,
                double(fp_sh.reused_total_bytes) / 1048576.0,
                double(fp_skip.reused_total_bytes) / 1048576.0);
}

void test_policy_matrix_exhaustive() {
    const V4PairMallNtPolicy legacy = V4PairMallNtPolicy::legacy();
    const V4PairFfnMode modes[4] = {
        V4PairFfnMode::Full, V4PairFfnMode::SharedOnly,
        V4PairFfnMode::Skip, V4PairFfnMode::ReuseRoutes,
    };

    // Heap-allocate trace buffer to confirm LSan cleanliness.
    auto trace = std::make_unique<std::vector<int>>();
    trace->reserve(4096);

    for (int ps = 0; ps < kNumV4Pairs; ++ps) {
        for (int cache_mode = -1; cache_mode <= 3; ++cache_mode) {
            for (int k_micro = 0; k_micro <= 4; ++k_micro) {
                for (int m_pass = 0; m_pass <= 4; ++m_pass) {
                    for (int M : {0, 1, 2, 4, 6, 8, 16, 17, 18, 256}) {
                        for (V4PairFfnMode fm : modes) {
                            for (int lc = 0; lc <= 1; ++lc) {
                                for (int rtk = 0; rtk <= 1; ++rtk) {
                                    for (int rsk = 0; rsk <= 1; ++rsk) {
                                        const bool lc_on = (lc != 0) && (fm != V4PairFfnMode::Skip);
                                        const V4PairMallNtPolicy pol = resolve_v4_pair_mall_policy(
                                            cache_mode, m_pass, k_micro, M,
                                            fm, lc_on, rtk != 0, rsk != 0);

                                        // Hard invariant: 512E routed MoE experts ALWAYS stay -1 (NT=1).
                                        check(pol.routed_moe_experts == -1,
                                              "Routed MoE 512E must NEVER be cached in MALL");

                                        const bool should_be_legacy =
                                            (cache_mode <= 0 || cache_mode > 2) ||
                                            (k_micro < 2) ||
                                            (M < 1 || M > 17) ||
                                            (m_pass < 1 || m_pass > k_micro);
                                        if (should_be_legacy) {
                                            check(pol == legacy, "Disabled/out-of-range case must return legacy");
                                            continue;
                                        }

                                        const int expected_nt =
                                            (cache_mode == 2 && m_pass == k_micro) ? 1 : 0;
                                        check(pol.dense == expected_nt, "dense nt mismatch");
                                        check(pol.dsa_kv == (rsk ? -1 : expected_nt), "dsa_kv nt mismatch");
                                        check(pol.indexer == (rtk ? -1 : expected_nt), "indexer nt mismatch");
                                        check(pol.shexp == (fm == V4PairFfnMode::Skip ? -1 : expected_nt),
                                              "shexp nt mismatch");
                                        const bool exp_rb = (fm == V4PairFfnMode::Full ||
                                                             fm == V4PairFfnMode::ReuseRoutes ||
                                                             lc_on);
                                        check(pol.routed_bridge == (exp_rb ? expected_nt : -1),
                                              "routed_bridge nt mismatch");
                                        const bool exp_gate = (fm == V4PairFfnMode::Full || lc_on);
                                        check(pol.gate == (exp_gate ? expected_nt : -1),
                                              "gate nt mismatch");

                                        // Verify kernel_contract.cuh translation agrees exactly.
                                        check(!hf::nefon_nontemporal_weight_loads(M, 0),
                                              "nt_override=0 must force cached for M in [1,17]");
                                        check(hf::nefon_nontemporal_weight_loads(M, 1),
                                              "nt_override=1 must force NT for M in [1,17]");
                                        if (ps == 0 && M == 4 && fm == V4PairFfnMode::SharedOnly && lc_on && rtk && rsk) {
                                            trace->push_back(pol.dense);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Spot-check exact 3x1 and 2x1 sequences for mode=1 and mode=2 on LC-DMoE (M=4).
    const auto m1_3 = resolve_v4_pair_mall_policy(1, 1, 3, 4, V4PairFfnMode::SharedOnly, true, true, true);
    const auto m2_3 = resolve_v4_pair_mall_policy(1, 2, 3, 4, V4PairFfnMode::SharedOnly, true, true, true);
    const auto m3_3 = resolve_v4_pair_mall_policy(1, 3, 3, 4, V4PairFfnMode::SharedOnly, true, true, true);
    check(m1_3.dense == 0 && m2_3.dense == 0 && m3_3.dense == 0, "mode=1 3x1 must be 0/0/0");
    check(m1_3.shexp == 0 && m1_3.routed_bridge == 0 && m1_3.gate == 0, "mode=1 LC-DMoE caches shexp/rb/gate");
    check(m1_3.indexer == -1 && m1_3.dsa_kv == -1 && m1_3.routed_moe_experts == -1,
          "mode=1 LC-DMoE skips non-reused indexer/dsa_kv and 512E MoE");

    const auto e1_3 = resolve_v4_pair_mall_policy(2, 1, 3, 4, V4PairFfnMode::SharedOnly, true, true, true);
    const auto e2_3 = resolve_v4_pair_mall_policy(2, 2, 3, 4, V4PairFfnMode::SharedOnly, true, true, true);
    const auto e3_3 = resolve_v4_pair_mall_policy(2, 3, 3, 4, V4PairFfnMode::SharedOnly, true, true, true);
    check(e1_3.dense == 0 && e2_3.dense == 0 && e3_3.dense == 1, "mode=2 3x1 must be 0/0/1");
    check(e3_3.shexp == 1 && e3_3.routed_bridge == 1 && e3_3.gate == 1, "mode=2 m=3 streams reused weights");
    check(e3_3.indexer == -1 && e3_3.dsa_kv == -1 && e3_3.routed_moe_experts == -1,
          "mode=2 m=3 preserves -1 on non-reused/MoE");

    const auto e1_2 = resolve_v4_pair_mall_policy(2, 1, 2, 2, V4PairFfnMode::SharedOnly, true, true, true);
    const auto e2_2 = resolve_v4_pair_mall_policy(2, 2, 2, 2, V4PairFfnMode::SharedOnly, true, true, true);
    check(e1_2.dense == 0 && e2_2.dense == 1, "mode=2 2x1 must be 0/1");

    const auto k1_m = resolve_v4_pair_mall_policy(2, 1, 1, 2, V4PairFfnMode::Full, false, false, false);
    check(k1_m == legacy, "k_micro=1 must never disable NT");
    const auto m18_m = resolve_v4_pair_mall_policy(1, 1, 3, 18, V4PairFfnMode::Full, false, false, false);
    check(m18_m == legacy, "M=18 must return legacy");
    check(!hf::nefon_nontemporal_weight_loads(18, 0), "M=18 unaffected by nt_override=0");
    check(!hf::nefon_nontemporal_weight_loads(18, 1), "M=18 unaffected by nt_override=1");
    check(!trace->empty(), "trace buffer populated");

    std::printf("  [OK] exhaustive policy matrix (%zu trace samples, 0 violations)\n", trace->size());
}

}  // namespace

int main() {
    std::printf("[test_w90_v4_pair_mall_reuse_cpu] Running...\n");
    test_settings_registry();
    test_pair_weight_budget();
    test_policy_matrix_exhaustive();
    std::printf("[PASS] test_w90_v4_pair_mall_reuse_cpu (%d checks, 0 failures)\n", g_checks);
    return 0;
}
