// Wave-135-A (CONTRACT_12a): TVD=0 frequency-ordered expert+router-column permutation
// planner CPU/ASan/UBSan regression tests (0% GPU).
#include "nemochonk_w135_a_moe_hotperm.hpp"
#include "nemochonk_router_int8.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        std::fflush(stdout);
        ++g_fails;
    }
}

template <typename T>
void check_eq(T got, T want, const char* what) {
    ++g_checks;
    if (!(got == want)) {
        std::printf("FAIL: %s (got=%lld want=%lld)\n", what,
                    static_cast<long long>(got), static_cast<long long>(want));
        std::fflush(stdout);
        ++g_fails;
    }
}

std::string make_tmp_json(const std::string& name, const nlohmann::json& j) {
    const auto p = std::filesystem::temp_directory_path() / name;
    std::ofstream f(p, std::ios::binary);
    f << j.dump();
    f.close();
    return p.string();
}

nlohmann::json make_hits_json(int layers, int experts, uint64_t total_hits,
                              const std::vector<std::vector<uint64_t>>& counts) {
    nlohmann::json j;
    j["counts"] = counts;
    j["enabled"] = true;
    j["experts_per_layer"] = experts;
    j["le25_hit_experts"] = 0;
    j["snapshot"] = true;
    j["total_hits"] = total_hits;
    j["total_layers"] = layers;
    j["zero_hit_experts"] = 0;
    return j;
}

std::vector<std::vector<uint64_t>> synthetic_counts(int layers, int experts, uint64_t base) {
    std::vector<std::vector<uint64_t>> c(static_cast<size_t>(layers), std::vector<uint64_t>(static_cast<size_t>(experts), 0));
    uint64_t total = 0;
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            // Deterministic, non-uniform, with ties injected.
            uint64_t v = base + static_cast<uint64_t>((l * 131 + e * 17) % 1024);
            if (e % 97 == 0) v = base + 500; // tie group
            c[static_cast<size_t>(l)][static_cast<size_t>(e)] = v;
            total += v;
        }
    }
    (void)total;
    return c;
}

uint64_t counts_sum(const std::vector<std::vector<uint64_t>>& c) {
    uint64_t s = 0;
    for (const auto& r : c) for (uint64_t v : r) s += v;
    return s;
}

void test_bijection_and_tie_break() {
    const int L = 4;
    const int E = 16;
    auto counts = synthetic_counts(L, E, 1000);
    // Inject explicit ties: layer 0, experts 2 and 5 same hits.
    counts[0][2] = 99999;
    counts[0][5] = 99999;
    counts[0][7] = 99999;
    const uint64_t total = counts_sum(counts);
    const std::string path = make_tmp_json("w135a_ties.json", make_hits_json(L, E, total, counts));

    nemochonk::w135a::HotpermPlan plan;
    std::string err;
    const bool ok = nemochonk::w135a::build_hotperm_plan_from_hits_json(path, L, E, &plan, &err, /*allow_synthetic_low_hits=*/true);
    check(ok, "plan builds on synthetic tie case");
    check(err.empty(), "no error on synthetic tie case");
    check_eq(plan.num_layers, L, "plan layers");
    check_eq(plan.num_experts, E, "plan experts");
    check_eq(static_cast<long long>(plan.total_hits), static_cast<long long>(total), "plan total_hits");

    for (int l = 0; l < L; ++l) {
        const auto& p = plan.perm[static_cast<size_t>(l)];
        const auto& inv = plan.inv_perm[static_cast<size_t>(l)];
        check_eq(static_cast<int>(p.size()), E, "perm size");
        check_eq(static_cast<int>(inv.size()), E, "inv_perm size");
        std::vector<int> seen(static_cast<size_t>(E), 0);
        for (int new_e = 0; new_e < E; ++new_e) {
            const int old_e = p[static_cast<size_t>(new_e)];
            check(old_e >= 0 && old_e < E, "perm in range");
            if (old_e >= 0 && old_e < E) seen[static_cast<size_t>(old_e)]++;
            if (old_e >= 0 && old_e < E) {
                check_eq(inv[static_cast<size_t>(old_e)], static_cast<int32_t>(new_e), "inv_perm matches perm");
            }
        }
        for (int e = 0; e < E; ++e) check_eq(seen[static_cast<size_t>(e)], 1, "bijection exactly once");

        // Descending hits, tie-break ascending original id.
        for (int i = 1; i < E; ++i) {
            const int a = p[static_cast<size_t>(i - 1)];
            const int b = p[static_cast<size_t>(i)];
            const uint64_t ha = counts[static_cast<size_t>(l)][static_cast<size_t>(a)];
            const uint64_t hb = counts[static_cast<size_t>(l)][static_cast<size_t>(b)];
            const bool order_ok = (ha > hb) || (ha == hb && a < b);
            check(order_ok, "descending hits + tie-break ascending old_e");
        }
    }

    // Explicit tie check on layer 0.
    const auto& p0 = plan.perm[0];
    // experts 2,5,7 all have 99999, so they must appear in ascending original-id order.
    int pos2 = -1, pos5 = -1, pos7 = -1;
    for (int i = 0; i < E; ++i) {
        if (p0[static_cast<size_t>(i)] == 2) pos2 = i;
        if (p0[static_cast<size_t>(i)] == 5) pos5 = i;
        if (p0[static_cast<size_t>(i)] == 7) pos7 = i;
    }
    check(pos2 >= 0 && pos5 >= 0 && pos7 >= 0, "tied experts present");
    check(pos2 < pos5 && pos5 < pos7, "tie-break ascending original id (2<5<7)");

    std::filesystem::remove(path);
}

void test_min_hits_fail_closed() {
    const int L = 2;
    const int E = 8;
    std::vector<std::vector<uint64_t>> counts(static_cast<size_t>(L), std::vector<uint64_t>(static_cast<size_t>(E), 1));
    const uint64_t total = counts_sum(counts); // 16 < 20M
    const std::string path = make_tmp_json("w135a_lowhits.json", make_hits_json(L, E, total, counts));

    nemochonk::w135a::HotpermPlan plan;
    std::string err;
    const bool ok = nemochonk::w135a::build_hotperm_plan_from_hits_json(path, L, E, &plan, &err, /*allow_synthetic_low_hits=*/false);
    check(!ok, "N_min < 20M fails closed");
    check(err.find("insufficient live hits") != std::string::npos, "error mentions insufficient live hits");

    nemochonk::w135a::HotpermPlan plan2;
    std::string err2;
    const bool ok2 = nemochonk::w135a::build_hotperm_plan_from_hits_json(path, L, E, &plan2, &err2, /*allow_synthetic_low_hits=*/true);
    check(ok2, "synthetic low-hits override allows unit test");
    check(plan2.low_hits_override, "low_hits_override flag set");

    std::filesystem::remove(path);
}

void test_dim_mismatch_fail_closed() {
    const int L = 2;
    const int E = 8;
    auto counts = synthetic_counts(L, E, 1000);
    const uint64_t total = counts_sum(counts);
    const std::string path = make_tmp_json("w135a_dim.json", make_hits_json(L, E, total, counts));

    nemochonk::w135a::HotpermPlan plan;
    std::string err;
    check(!nemochonk::w135a::build_hotperm_plan_from_hits_json(path, L + 1, E, &plan, &err, true), "layer mismatch fails");
    check(!nemochonk::w135a::build_hotperm_plan_from_hits_json(path, L, E + 1, &plan, &err, true), "expert mismatch fails");

    // Bad total_hits declaration
    nlohmann::json bad = make_hits_json(L, E, total + 1, counts);
    const std::string badp = make_tmp_json("w135a_badtotal.json", bad);
    check(!nemochonk::w135a::build_hotperm_plan_from_hits_json(badp, L, E, &plan, &err, true), "total_hits mismatch fails");
    check(err.find("total_hits mismatch") != std::string::npos, "error mentions total_hits mismatch");

    std::filesystem::remove(path);
    std::filesystem::remove(badp);
}

void test_topk_mass_and_tvd0_identity_space() {
    // 64 seeds: verify joint permutation gives TVD=0 in identity space.
    const int L = 4;
    const int E = 64;
    auto counts = synthetic_counts(L, E, 100000);
    const uint64_t total = counts_sum(counts);
    const std::string path = make_tmp_json("w135a_tvd0.json", make_hits_json(L, E, total, counts));
    nemochonk::w135a::HotpermPlan plan = nemochonk::w135a::load_hotperm_plan_or_throw(path, L, E, true);

    // Top-K mass sanity: top64 >= top32, in [0,100].
    check(plan.top32_pct >= 0.0 && plan.top32_pct <= 100.0, "top32 in [0,100]");
    check(plan.top64_pct >= 0.0 && plan.top64_pct <= 100.0, "top64 in [0,100]");
    check(plan.top64_pct >= plan.top32_pct - 1e-12, "top64 >= top32");

    std::mt19937_64 rng(0x135AULL);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::uniform_real_distribution<float> wdist(0.0f, 1.0f);

    for (int seed = 0; seed < 64; ++seed) {
        for (int l = 0; l < L; ++l) {
            std::vector<float> logits(static_cast<size_t>(E));
            std::vector<float> expert_out(static_cast<size_t>(E)); // scalar "expert output" stand-in
            std::vector<float> topw(static_cast<size_t>(E));
            for (int e = 0; e < E; ++e) {
                logits[static_cast<size_t>(e)] = dist(rng);
                expert_out[static_cast<size_t>(e)] = dist(rng);
                topw[static_cast<size_t>(e)] = wdist(rng);
            }
            // Normalize topw as weights (simulate router top-k weights).
            float sw = 0.0f;
            for (float v : topw) sw += v;
            for (float& v : topw) v /= (sw > 0.0f ? sw : 1.0f);

            // Original-space top-k (k=8) selection by (logit desc, old_e asc).
            const int K = 8;
            std::vector<int> orig_idx(static_cast<size_t>(E));
            std::iota(orig_idx.begin(), orig_idx.end(), 0);
            std::stable_sort(orig_idx.begin(), orig_idx.end(), [&](int a, int b) {
                if (logits[static_cast<size_t>(a)] != logits[static_cast<size_t>(b)])
                    return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)];
                return a < b;
            });
            std::vector<int> topk_old(orig_idx.begin(), orig_idx.begin() + K);

            // Canonical original-space aggregation: sort selected by original id asc for deterministic reduction.
            std::vector<int> canon_old = topk_old;
            std::sort(canon_old.begin(), canon_old.end());
            double ref = 0.0;
            for (int old_e : canon_old) {
                ref += static_cast<double>(topw[static_cast<size_t>(old_e)]) * static_cast<double>(expert_out[static_cast<size_t>(old_e)]);
            }

            // Permuted space: logits'/weights'/outputs' indexed by new_e.
            const auto& p = plan.perm[static_cast<size_t>(l)];
            std::vector<float> logits_p(static_cast<size_t>(E));
            std::vector<float> out_p(static_cast<size_t>(E));
            std::vector<float> topw_p(static_cast<size_t>(E));
            for (int new_e = 0; new_e < E; ++new_e) {
                const int old_e = p[static_cast<size_t>(new_e)];
                logits_p[static_cast<size_t>(new_e)] = logits[static_cast<size_t>(old_e)];
                out_p[static_cast<size_t>(new_e)] = expert_out[static_cast<size_t>(old_e)];
                topw_p[static_cast<size_t>(new_e)] = topw[static_cast<size_t>(old_e)];
            }
            // Top-k selection in permuted space by (logit desc, new_e asc) gives same original set
            // but we need the same selection criterion as "router columns permuted with perm".
            // The router would emit logits in new_e order; top-k on that is equivalent.
            std::vector<int> perm_idx(static_cast<size_t>(E));
            std::iota(perm_idx.begin(), perm_idx.end(), 0);
            std::stable_sort(perm_idx.begin(), perm_idx.end(), [&](int a, int b) {
                if (logits_p[static_cast<size_t>(a)] != logits_p[static_cast<size_t>(b)])
                    return logits_p[static_cast<size_t>(a)] > logits_p[static_cast<size_t>(b)];
                return a < b;
            });
            std::vector<int> topk_new(perm_idx.begin(), perm_idx.begin() + K);

            // Identity-space canonical reduction: map new_e back to old_e, sort by old_e asc, sum.
            std::vector<int> canon_old_from_new;
            canon_old_from_new.reserve(static_cast<size_t>(K));
            for (int new_e : topk_new) canon_old_from_new.push_back(p[static_cast<size_t>(new_e)]);
            std::sort(canon_old_from_new.begin(), canon_old_from_new.end());

            // The selected original set must be identical.
            check(canon_old_from_new == canon_old, "joint perm top-k original identity set identical");

            double got = 0.0;
            for (int old_e : canon_old_from_new) {
                got += static_cast<double>(topw[static_cast<size_t>(old_e)]) * static_cast<double>(expert_out[static_cast<size_t>(old_e)]);
            }
            const double max_abs_diff = std::abs(got - ref);
            check(max_abs_diff == 0.0, "TVD=0 / max_abs_diff==0.0 in identity-space canonical reduction");
        }
    }

    // Also verify remap_counts_new_to_original round-trip.
    std::vector<uint32_t> counts_new(static_cast<size_t>(L * E), 0u);
    for (int l = 0; l < L; ++l) {
        for (int new_e = 0; new_e < E; ++new_e) {
            const int old_e = plan.perm[static_cast<size_t>(l)][static_cast<size_t>(new_e)];
            counts_new[static_cast<size_t>(l * E + new_e)] = static_cast<uint32_t>(counts[static_cast<size_t>(l)][static_cast<size_t>(old_e)] % 1000000ULL);
        }
    }
    const auto remapped = nemochonk::w135a::remap_counts_new_to_original(counts_new, L, E, plan.inv_perm);
    bool roundtrip_ok = (remapped.size() == counts_new.size());
    for (int l = 0; roundtrip_ok && l < L; ++l) {
        for (int old_e = 0; old_e < E; ++old_e) {
            const uint32_t want = static_cast<uint32_t>(counts[static_cast<size_t>(l)][static_cast<size_t>(old_e)] % 1000000ULL);
            if (remapped[static_cast<size_t>(l * E + old_e)] != want) roundtrip_ok = false;
        }
    }
    check(roundtrip_ok, "remap_counts_new_to_original round-trip to original IDs");

    std::filesystem::remove(path);
}

void test_isobyte_budget_verifier() {
    // Constants
    check_eq(static_cast<long long>(nemochonk::w135a::kQuantumBytesPerHalfBitPerMatrix), 196608LL, "QUANTUM_BYTES");
    check_eq(static_cast<long long>(nemochonk::w135a::kMatrixOverheadBytes), 9732LL, "MATRIX_OVERHEAD_BYTES");
    check_eq(static_cast<long long>(nemochonk::w135a::kMatricesPerExpert), 2LL, "MATRICES_PER_EXPERT");
    // COLD_BYTES = 2*9732 + 4*196608 = 19464 + 786432 = 805896
    check_eq(static_cast<long long>(nemochonk::w135a::kColdBytesPerExpert), 805896LL, "COLD_BYTES");

    // Happy path: disjoint, budget exact.
    nemochonk::w135a::IsoByteBudgetInput in;
    in.num_layers = 2;
    in.num_experts = 8;
    in.cold_ids = {0, 1, 2};
    in.hot_upgrade_ids = {3, 4};
    in.high_hessian_ids = {5};
    in.freed_bytes = 1000;
    in.spent_bytes = 700;
    in.kv_reserve_bytes = 300;
    nemochonk::w135a::IsoByteBudgetResult out;
    std::string err;
    check(nemochonk::w135a::verify_isobyte_budget_2p0b(in, &out, &err), "isobyte happy path");
    check(out.ok && out.disjoint_cold_hot && out.disjoint_cold_high_hessian && out.budget_ok, "isobyte flags");
    check_eq(static_cast<long long>(out.remaining_bytes), 0LL, "remaining bytes 0");

    // Disjointness: cold ∩ hot_upgrade
    {
        auto bad = in;
        bad.hot_upgrade_ids = {2, 9};
        nemochonk::w135a::IsoByteBudgetResult o;
        std::string e;
        check(!nemochonk::w135a::verify_isobyte_budget_2p0b(bad, &o, &e), "cold∩hot fails");
        check(e.find("cold ∩ hot_upgrade") != std::string::npos, "cold∩hot error");
    }
    // Disjointness: cold ∩ high_hessian
    {
        auto bad = in;
        bad.high_hessian_ids = {1};
        nemochonk::w135a::IsoByteBudgetResult o;
        std::string e;
        check(!nemochonk::w135a::verify_isobyte_budget_2p0b(bad, &o, &e), "cold∩high_hessian fails");
        check(e.find("cold ∩ high_hessian") != std::string::npos, "cold∩high_hessian error");
    }
    // Budget overflow
    {
        auto bad = in;
        bad.kv_reserve_bytes = 301;
        nemochonk::w135a::IsoByteBudgetResult o;
        std::string e;
        check(!nemochonk::w135a::verify_isobyte_budget_2p0b(bad, &o, &e), "budget overflow fails");
        check(e.find("spent + kv_reserve > freed") != std::string::npos, "overflow error");
    }
    // Duplicate id fails closed
    {
        auto bad = in;
        bad.cold_ids = {1, 1};
        nemochonk::w135a::IsoByteBudgetResult o;
        std::string e;
        check(!nemochonk::w135a::verify_isobyte_budget_2p0b(bad, &o, &e), "duplicate cold id fails");
    }
    // Out of range id fails closed
    {
        auto bad = in;
        bad.hot_upgrade_ids = {99};
        nemochonk::w135a::IsoByteBudgetResult o;
        std::string e;
        check(!nemochonk::w135a::verify_isobyte_budget_2p0b(bad, &o, &e), "out-of-range id fails");
    }
    // Negative id fails closed
    {
        auto bad = in;
        bad.cold_ids = {-1};
        nemochonk::w135a::IsoByteBudgetResult o;
        std::string e;
        check(!nemochonk::w135a::verify_isobyte_budget_2p0b(bad, &o, &e), "negative id fails");
    }
    // uint64 overflow in spent+kv_reserve fails closed
    {
        auto bad = in;
        bad.spent_bytes = std::numeric_limits<uint64_t>::max();
        bad.kv_reserve_bytes = 1;
        nemochonk::w135a::IsoByteBudgetResult o;
        std::string e;
        check(!nemochonk::w135a::verify_isobyte_budget_2p0b(bad, &o, &e), "uint64 overflow fails");
        check(e.find("overflows") != std::string::npos, "overflow mention");
    }
}

void test_real_596m_json_if_present() {
    const std::string path = "/tmp/live_4481_expert_hits_w132b_596m.json";
    std::ifstream f(path);
    if (!f.good()) {
        std::printf("INFO: real 596M hits JSON not found at %s (synthetic fallback already tested)\n", path.c_str());
        return;
    }
    f.close();

    nemochonk::w135a::HotpermPlan plan;
    std::string err;
    const bool ok = nemochonk::w135a::build_hotperm_plan_from_hits_json(path, 28, 512, &plan, &err, /*allow_synthetic_low_hits=*/false);
    check(ok, "real 596M JSON parses");
    if (!ok) {
        std::printf("INFO: real JSON parse error: %s\n", err.c_str());
        return;
    }
    check_eq(plan.num_layers, 28, "real layers=28");
    check_eq(plan.num_experts, 512, "real experts=512");
    check(plan.total_hits >= 20000000ULL, "real total_hits >= 20M");
    check(!plan.low_hits_override, "real JSON not low-hits override");

    // Bijection
    for (int l = 0; l < 28; ++l) {
        std::vector<int> seen(512, 0);
        for (int new_e = 0; new_e < 512; ++new_e) {
            const int old_e = plan.perm[static_cast<size_t>(l)][static_cast<size_t>(new_e)];
            check(old_e >= 0 && old_e < 512, "real perm in range");
            if (old_e >= 0 && old_e < 512) seen[static_cast<size_t>(old_e)]++;
        }
        for (int e = 0; e < 512; ++e) check_eq(seen[static_cast<size_t>(e)], 1, "real bijection");
    }

    std::printf("INFO: real 596M hits total=%llu top32=%.4f%% top64=%.4f%%\n",
                static_cast<unsigned long long>(plan.total_hits),
                plan.top32_pct, plan.top64_pct);
}

void test_settings_registry_uniqueness() {
    const auto& defs = hf::settings::registry();
    std::set<std::string_view> names;
    bool unique = true;
    int duplicates = 0;
    bool found_hotperm = false;
    for (const auto& d : defs) {
        if (!names.insert(std::string_view(d.name)).second) {
            unique = false;
            ++duplicates;
        }
        if (std::string_view(d.name) == "NEFON_MOE_HOTPERM_HITS_JSON") {
            found_hotperm = true;
            check(d.type == hf::settings::Type::String, "hotperm setting is string");
            check(std::string_view(d.default_value ? d.default_value : "") == std::string_view(""), "hotperm default empty (OFF)");
        }
    }
    check(unique, "settings registry names unique (0 duplicates on b80026a)");
    check_eq(static_cast<long long>(duplicates), 0LL, "settings registry duplicate count == 0");
    check(found_hotperm, "NEFON_MOE_HOTPERM_HITS_JSON registered");
}

void test_router_int8_gemv_meancone_bias_permutation_parity_64_seeds() {
    // W135-A2: exact TVD=0 parity for router_int8 (QuantizedRouterLayer) row+scalar permutation.
    // For each seed: build original q_packed/row_sc/mean_cone/bias/x, compute original GEMV+bias,
    // gather q_packed rows and row_sc/bias by perm[new_e]=old_e, compute permuted GEMV+bias,
    // map back by inv_perm, require max_abs_diff == 0.0.
    const int L = 2;
    const int E = 64;
    const int H = 256; // divisible by 4
    const int M = 3;   // batch tokens
    const uint32_t WPR = static_cast<uint32_t>(H / 4);

    auto counts = synthetic_counts(L, E, 50000);
    const uint64_t total = counts_sum(counts);
    const std::string path = make_tmp_json("w135a2_router_int8.json", make_hits_json(L, E, total, counts));
    nemochonk::w135a::HotpermPlan plan = nemochonk::w135a::load_hotperm_plan_or_throw(path, L, E, true);

    std::mt19937 rng(0xA2A2A2A2u);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> sdist(0.001f, 0.25f);
    std::uniform_real_distribution<float> gdist(0.5f, 2.0f);

    for (int seed = 0; seed < 64; ++seed) {
        const bool use_norm = (seed % 2) == 0;
        const bool use_mean_cone = (seed % 3) != 0;
        const uint32_t layer = static_cast<uint32_t>(seed % L);
        const auto& perm = plan.perm[static_cast<size_t>(layer)];
        const auto& invp = plan.inv_perm[static_cast<size_t>(layer)];

        std::vector<uint32_t> q_orig(static_cast<size_t>(E) * WPR, 0u);
        std::vector<float> row_sc_orig(static_cast<size_t>(E), 0.0f);
        std::vector<float> bias_orig(static_cast<size_t>(E), 0.0f);
        std::vector<uint16_t> mc_f16(static_cast<size_t>(H), 0u);
        std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(H), 0.0f);
        std::vector<float> norm_w(static_cast<size_t>(H), 1.0f);

        for (int e = 0; e < E; ++e) {
            row_sc_orig[static_cast<size_t>(e)] = sdist(rng);
            bias_orig[static_cast<size_t>(e)] = fdist(rng) * 0.1f;
            for (uint32_t w = 0; w < WPR; ++w) {
                const int8_t b0 = static_cast<int8_t>(idist(rng));
                const int8_t b1 = static_cast<int8_t>(idist(rng));
                const int8_t b2 = static_cast<int8_t>(idist(rng));
                const int8_t b3 = static_cast<int8_t>(idist(rng));
                q_orig[static_cast<size_t>(e) * WPR + w] = hf::nemochonk::router_int8::pack_i8x4_u32(b0, b1, b2, b3);
            }
        }
        for (int d = 0; d < H; ++d) {
            const float mcv = use_mean_cone ? (fdist(rng) * 0.01f) : 0.0f;
            mc_f16[static_cast<size_t>(d)] = hf::nemochonk::router_int8::f32_to_f16_bits(mcv);
            norm_w[static_cast<size_t>(d)] = use_norm ? gdist(rng) : 1.0f;
        }
        for (int m = 0; m < M; ++m) {
            for (int d = 0; d < H; ++d) {
                x[static_cast<size_t>(m) * static_cast<size_t>(H) + static_cast<size_t>(d)] = fdist(rng);
            }
        }

        std::vector<float> y_orig(static_cast<size_t>(M) * static_cast<size_t>(E), 0.0f);
        const bool ok_orig = hf::nemochonk::router_int8::eval_router_int8_gemv_cpu(
            q_orig.data(), row_sc_orig.data(),
            use_mean_cone ? mc_f16.data() : nullptr,
            x.data(), y_orig.data(),
            static_cast<uint32_t>(E), static_cast<uint32_t>(H), static_cast<uint32_t>(M),
            static_cast<uint32_t>(H), static_cast<uint32_t>(E),
            use_norm ? norm_w.data() : nullptr);
        check(ok_orig, "router_int8 gemv original ok");
        // Add bias (bias is applied outside GEMV in engine).
        for (int m = 0; m < M; ++m) {
            for (int e = 0; e < E; ++e) {
                y_orig[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(e)] += bias_orig[static_cast<size_t>(e)];
            }
        }

        // Permute q_packed rows + row_sc + bias by perm[new_e]=old_e. mean_cone stays [H].
        std::vector<uint32_t> q_perm(static_cast<size_t>(E) * WPR, 0u);
        nemochonk::w135a::gather_rows_by_perm(q_orig.data(), q_perm.data(), E, static_cast<size_t>(WPR), perm);
        const std::vector<float> row_sc_perm = nemochonk::w135a::gather_vector_by_perm(row_sc_orig, perm);
        const std::vector<float> bias_perm = nemochonk::w135a::gather_vector_by_perm(bias_orig, perm);

        std::vector<float> y_perm(static_cast<size_t>(M) * static_cast<size_t>(E), 0.0f);
        const bool ok_perm = hf::nemochonk::router_int8::eval_router_int8_gemv_cpu(
            q_perm.data(), row_sc_perm.data(),
            use_mean_cone ? mc_f16.data() : nullptr,
            x.data(), y_perm.data(),
            static_cast<uint32_t>(E), static_cast<uint32_t>(H), static_cast<uint32_t>(M),
            static_cast<uint32_t>(H), static_cast<uint32_t>(E),
            use_norm ? norm_w.data() : nullptr);
        check(ok_perm, "router_int8 gemv permuted ok");
        for (int m = 0; m < M; ++m) {
            for (int new_e = 0; new_e < E; ++new_e) {
                y_perm[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(new_e)] += bias_perm[static_cast<size_t>(new_e)];
            }
        }

        // Map back to original ID space and compare exactly.
        double max_abs_diff = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int old_e = 0; old_e < E; ++old_e) {
                const int new_e = static_cast<int>(invp[static_cast<size_t>(old_e)]);
                const float got = y_perm[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(new_e)];
                const float ref = y_orig[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(old_e)];
                const double d = std::abs(static_cast<double>(got) - static_cast<double>(ref));
                if (d > max_abs_diff) max_abs_diff = d;
            }
        }
        check(max_abs_diff == 0.0, "router_int8 permuted GEMV+mean_cone+bias max_abs_diff == 0.0 after inv_perm");
    }

    std::filesystem::remove(path);
}

void test_physical_slab_contiguity_new_e_order() {
    // W135-A2: full-VRAM EXL3 upload iterates new_e = 0..E-1 per layer and carves linearly.
    // Simulate the carve+upload order and assert that offsets are contiguous and top-64 prefix
    // is physically contiguous at the front of each layer's slab.
    const int L = 3;
    const int E = 128;
    const size_t expert_bytes = 805896; // COLD_BYTES per expert (also representative slab unit)
    const size_t align = 256;

    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };

    auto counts = synthetic_counts(L, E, 50000);
    const uint64_t total = counts_sum(counts);
    const std::string path = make_tmp_json("w135a2_slab.json", make_hits_json(L, E, total, counts));
    nemochonk::w135a::HotpermPlan plan = nemochonk::w135a::load_hotperm_plan_or_throw(path, L, E, true);

    for (int l = 0; l < L; ++l) {
        // Simulate full-VRAM path: iterate new_e = 0..E-1, carve linearly.
        size_t v_off = 0;
        std::vector<size_t> off(static_cast<size_t>(E), 0);
        std::vector<size_t> sz(static_cast<size_t>(E), 0);
        for (int new_e = 0; new_e < E; ++new_e) {
            off[static_cast<size_t>(new_e)] = v_off;
            sz[static_cast<size_t>(new_e)] = expert_bytes;
            v_off += align256(expert_bytes);
            (void)align;
        }
        // Contiguity: offsets strictly increasing and adjacent.
        for (int new_e = 1; new_e < E; ++new_e) {
            const size_t expect = off[static_cast<size_t>(new_e - 1)] + align256(sz[static_cast<size_t>(new_e - 1)]);
            check(off[static_cast<size_t>(new_e)] == expect, "slab offset contiguous (new_e order)");
            check(off[static_cast<size_t>(new_e)] > off[static_cast<size_t>(new_e - 1)], "slab offset strictly increasing");
        }
        // Top-64 prefix is contiguous at front of layer slab.
        check(off[0] == 0, "slab top-0 starts at layer front");
        size_t sum64 = 0;
        for (int i = 0; i < 64; ++i) sum64 += align256(sz[static_cast<size_t>(i)]);
        check(off[63] + align256(sz[63]) == sum64, "sum_bytes(0..63) contiguous at front");
        // Verify the mapped src_e for 0..63 are the 64 hottest original experts.
        std::vector<int> top64_old;
        top64_old.reserve(64);
        for (int new_e = 0; new_e < 64; ++new_e) top64_old.push_back(plan.perm[static_cast<size_t>(l)][static_cast<size_t>(new_e)]);
        // They must be the same set as the 64 highest-hit original experts.
        std::vector<int> by_hit(static_cast<size_t>(E));
        std::iota(by_hit.begin(), by_hit.end(), 0);
        // Reconstruct counts for this layer (synthetic_counts is deterministic).
        auto counts2 = synthetic_counts(L, E, 50000);
        std::stable_sort(by_hit.begin(), by_hit.end(), [&](int a, int b) {
            const uint64_t ha = counts2[static_cast<size_t>(l)][static_cast<size_t>(a)];
            const uint64_t hb = counts2[static_cast<size_t>(l)][static_cast<size_t>(b)];
            if (ha != hb) return ha > hb;
            return a < b;
        });
        std::vector<int> expect_top64(by_hit.begin(), by_hit.begin() + 64);
        std::vector<int> got_top64 = top64_old;
        check(got_top64 == expect_top64, "top-64 contiguous slab slots map to 64 hottest original experts");
    }

    std::filesystem::remove(path);
}

} // namespace

int main() {
    test_bijection_and_tie_break();
    test_min_hits_fail_closed();
    test_dim_mismatch_fail_closed();
    test_topk_mass_and_tvd0_identity_space();
    test_isobyte_budget_verifier();
    test_router_int8_gemv_meancone_bias_permutation_parity_64_seeds();
    test_physical_slab_contiguity_new_e_order();
    test_real_596m_json_if_present();
    test_settings_registry_uniqueness();

    std::printf("W135-A moe hotperm CPU tests: %d checks, %d fails\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
