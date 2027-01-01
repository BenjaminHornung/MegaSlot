// Wave-130B: pure-C++20 CPU test for the EXL3 MoE M=6..16 / m=1 KV-gather forensic audit and the
// two opt-in W100 two-bucket MoE turbo flags (both default "0" => bit-identical 7330681).
//
//  [T1] settings_registry: unique names, both W130-B flags Bool + default "0".
//  [T2] NEFON_W130B_MOE_W100_SKIP_DEAD_BUCKETS predicates + brute-force proof that the skipped
//       launches are provably empty (num_hot == 0 for M <= 6; num_cold == num_cold_u12 for M <= 2)
//       and that the predicates are TIGHT (M >= 7 / M >= 3 admit non-empty buckets).
//  [T3] NEFON_W130B_MOE_W100_PAR_GROUPER: byte-identical W100TwoBucketPlanDev vs the legacy
//       build_two_bucket_plan_cpu mirror on router-style + adversarial + invalid-id inputs.
//  [T4] FORCE_M8 / CAP_M4 policy: no-op at CAP_M4=0, never splits M into passes (M=12 -> 8).
//  [T5] All 5 use_hip_dot2_for_m sites' shared gate: M in [2..16] with DOT2_M16=1 (W124-A2 wired).
//  [T6] kv_stash_gather PCIe audit numbers: entries vs unique phys rows (no software dedup),
//       implied wire bytes vs the 1.45 ms stage -> Infinity-Cache-absorbed duplicates [H].
//
// 0% GPU: no HIP/CUDA symbols are touched.

#define W100_B4_HYBRID_MOE_CPU_ONLY 1
#include "nemochonk_w100_b4_hybrid_moe.cuh"
#include "m56_fast_path.hpp"
#include "exl3_dot2_m16_bounds.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

// ---------------------------------------------------------------------------
// [T1] registry
// ---------------------------------------------------------------------------
void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::set<std::string> seen;
    int dupes = 0, found_skip = 0, found_par = 0;
    for (const auto& s : reg) {
        if (!seen.insert(s.name).second) ++dupes;
        const std::string nm(s.name);
        if (nm == "NEFON_W130B_MOE_W100_SKIP_DEAD_BUCKETS") {
            ++found_skip;
            check(s.type == hf::settings::Type::Bool, "SKIP_DEAD_BUCKETS must be Bool");
            check(std::string(s.default_value) == "0", "SKIP_DEAD_BUCKETS must default to \"0\"");
        }
        if (nm == "NEFON_W130B_MOE_W100_PAR_GROUPER") {
            ++found_par;
            check(s.type == hf::settings::Type::Bool, "PAR_GROUPER must be Bool");
            check(std::string(s.default_value) == "0", "PAR_GROUPER must default to \"0\"");
        }
    }
    check(dupes == 0, "settings_registry must have 0 duplicate names");
    check(found_skip == 1, "NEFON_W130B_MOE_W100_SKIP_DEAD_BUCKETS registered exactly once");
    check(found_par == 1, "NEFON_W130B_MOE_W100_PAR_GROUPER registered exactly once");
    std::printf("[T1] settings_registry unique (%zu total, 0 duplicates), both W130-B defaults == \"0\"\n", seen.size());
}

// ---------------------------------------------------------------------------
// router-style topk generator (distinct experts per row, Zipf-ish hot experts)
// ---------------------------------------------------------------------------
std::vector<int32_t> gen_router(int M, int K, int E, std::mt19937_64& rng, double zipf = 1.0) {
    std::vector<int32_t> ids(size_t(M) * size_t(K), -1);
    std::vector<double> w(size_t(std::max(1, E)));
    for (int e = 0; e < E; ++e) w[size_t(e)] = 1.0 / std::pow(double(e + 1), zipf);
    for (int m = 0; m < M; ++m) {
        std::unordered_set<int32_t> used;
        int k = 0;
        // weighted sampling without replacement (E English / reservoir-free simple rejection)
        while (k < K && int(used.size()) < E) {
            double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            double tot = 0.0;
            for (int e = 0; e < E; ++e) if (!used.count(e)) tot += w[size_t(e)];
            double acc = 0.0, target = r * tot;
            int pick = -1;
            for (int e = 0; e < E; ++e) {
                if (used.count(e)) continue;
                acc += w[size_t(e)];
                if (acc >= target) { pick = e; break; }
            }
            if (pick < 0) for (int e = E - 1; e >= 0; --e) if (!used.count(e)) { pick = e; break; }
            used.insert(pick);
            ids[size_t(m) * size_t(K) + size_t(k)] = pick;
            ++k;
        }
    }
    return ids;
}

// ---------------------------------------------------------------------------
// [T2] dead-bucket predicates + proof
// ---------------------------------------------------------------------------
void test_dead_bucket_predicates() {
    using hf::nemochonk::w100_moe::resolve_w130b_dead_buckets;
    using hf::nemochonk::w100_moe::build_two_bucket_plan_cpu;
    using hf::nemochonk::w100_moe::W100TwoBucketPlanDev;
    constexpr int kColdMax = hf::nemochonk::w100_moe::kW100ColdMaxM;    // 6
    constexpr int kHotMin = hf::nemochonk::w100_moe::kW100HotMinM;      // 7
    constexpr int kFastMax = hf::nemochonk::w100_moe::kW100ColdFastMaxM; // 2
    for (int M = 0; M <= 32; ++M) {
        const auto off = resolve_w130b_dead_buckets(M, false);
        check(!off.skip_hot_w1w2 && !off.skip_warm_w2, "flag OFF never skips (bit-identical 7330681)");
        const auto on = resolve_w130b_dead_buckets(M, true);
        check(on.skip_hot_w1w2 == (M >= 2 && M <= kColdMax), "skip_hot iff 2 <= M <= 6");
        check(on.skip_warm_w2 == (M >= 2 && M <= kFastMax), "skip_warm iff 2 <= M <= 2");
    }
    // Brute force: for every M <= 6 and many random router draws, num_hot == 0 (hot kernels are no-ops).
    std::mt19937_64 rng(130130);
    W100TwoBucketPlanDev plan{};
    long hot_nonempty = 0, warm_nonempty_lt3 = 0, hot_nonempty_ge7 = 0, warm_nonempty_ge3 = 0;
    for (int M = 2; M <= 16; ++M) {
        for (int K : {1, 2, 3, 5, 10, 16}) {
            for (int E : {1, 2, 7, 16, 64, 512}) {
                for (int it = 0; it < 25; ++it) {
                    const auto ids = gen_router(M, K, E, rng, (it & 1) ? 1.3 : 0.4);
                    build_two_bucket_plan_cpu(ids.data(), M * K, E, plan);
                    if (plan.num_hot > 0) {
                        if (M <= kColdMax) ++hot_nonempty;
                        if (M >= kHotMin) ++hot_nonempty_ge7;
                    }
                    const int warm = plan.num_cold - plan.num_cold_u12;
                    if (warm > 0) {
                        if (M <= kFastMax) ++warm_nonempty_lt3;
                        if (M >= kFastMax + 1) ++warm_nonempty_ge3;
                    }
                }
            }
        }
    }
    check(hot_nonempty == 0, "PROOF: num_hot == 0 for all M <= 6 (cnt <= M < 7) -> hot W1/W2 launches are pure no-ops");
    check(warm_nonempty_lt3 == 0, "PROOF: num_cold == num_cold_u12 for all M <= 2 (cnt <= 2) -> warm W2 launch is a no-op");
    check(hot_nonempty_ge7 > 0, "TIGHT: M >= 7 admits a non-empty hot bucket (cannot be host-skipped)");
    check(warm_nonempty_ge3 > 0, "TIGHT: M >= 3 admits a non-empty warm lane (cannot be host-skipped)");
    // Deterministic tightness witness: M=7 rows all pick the same expert -> cnt=7 -> hot.
    {
        std::vector<int32_t> ids(7, 3);
        build_two_bucket_plan_cpu(ids.data(), 7, 8, plan);
        check(plan.num_hot == 1 && plan.hot_cnt[0] == 7, "M=7 same-expert witness -> num_hot=1");
    }
    std::printf("[T2] dead-bucket: flag-OFF never skips; skip_hot iff M<=6, skip_warm iff M<=2; proof over %d draws\n",
                (16 - 1) * 6 * 6 * 25);
}

// ---------------------------------------------------------------------------
// [T3] parallel grouper plan byte-equality
// ---------------------------------------------------------------------------
void test_parallel_grouper_plan_equality() {
    using hf::nemochonk::w100_moe::build_two_bucket_plan_cpu;
    using hf::nemochonk::w100_moe::build_two_bucket_plan_parallel_cpu;
    using hf::nemochonk::w100_moe::w130b_parallel_grouper_supported;
    using hf::nemochonk::w100_moe::W100TwoBucketPlanDev;
    using hf::nemochonk::w100_moe::kW130BMaxDirectE;
    check(!w130b_parallel_grouper_supported(0), "E=0 unsupported");
    check(!w130b_parallel_grouper_supported(-5), "E<0 unsupported");
    check(w130b_parallel_grouper_supported(512), "E=512 supported (nemochonk)");
    check(w130b_parallel_grouper_supported(kW130BMaxDirectE), "E=1024 supported");
    check(!w130b_parallel_grouper_supported(kW130BMaxDirectE + 1), "E=1025 unsupported -> legacy fallback");

    W100TwoBucketPlanDev a{}, b{};
    std::mt19937_64 rng(2026130);
    long cases = 0;
    auto cmp = [&](const std::vector<int32_t>& ids, int E, const char* tag) {
        std::memset(&a, 0xA5, sizeof(a));
        std::memset(&b, 0x5A, sizeof(b));
        build_two_bucket_plan_cpu(ids.data(), static_cast<int>(ids.size()), E, a);
        build_two_bucket_plan_parallel_cpu(ids.data(), static_cast<int>(ids.size()), E, b);
        const bool same = (std::memcmp(&a, &b, sizeof(a)) == 0);
        ++cases;
        if (!same) {
            std::fprintf(stderr, "FAIL: plan mismatch (%s, pairs=%zu E=%d num_cold %d/%d num_hot %d/%d u12 %d/%d)\n",
                         tag, ids.size(), E, a.num_cold, b.num_cold, a.num_hot, b.num_hot, a.num_cold_u12, b.num_cold_u12);
        }
        check(same, "parallel grouper plan must be byte-identical to legacy");
    };
    // (a) router-style: M=2..16 x K x E, Zipf mix (realistic B=4 M=12/K=10/E=512 included).
    for (int M = 2; M <= 16; ++M)
        for (int K : {1, 2, 3, 4, 8, 10, 16})
            for (int E : {1, 2, 7, 31, 32, 33, 64, 100, 512, 1024})
                for (int it = 0; it < 6; ++it)
                    cmp(gen_router(M, K, E, rng, (it & 1) ? 1.5 : 0.3), E, "router");
    // (b) adversarial round-boundary duplicates (pairs straddling 32-lane rounds) and hot experts.
    {
        {   // all same expert (cnt = pairs; <= 16 keeps W100 contract, > 16 documented boundary skipped)
            for (int n = 2; n <= 16; ++n) { std::vector<int32_t> v(size_t(n), 5); cmp(v, 8, "all-same"); }
        }
        {   // Duplicates straddling the 32-lane round boundaries (31|32, 63|64, 95|96) with every cnt <= 16
            // (W100 contract: M <= 16 with distinct-per-row routing => cnt <= 16).
            std::vector<int32_t> v(120);
            for (int p = 0; p < 120; ++p) v[size_t(p)] = 1000 + p;             // all distinct (E=1024 table)
            v[1] = v[0];                                                          // cnt 2 @ round 0
            v[31] = v[32] = v[33] = 2001;                                         // cnt 3 across 31|32
            v[63] = v[64] = 2002;                                                 // cnt 2 across 63|64
            for (int p = 95; p <= 98; ++p) v[size_t(p)] = 2003;                  // cnt 4 across 95|96
            for (int p = 10; p <= 21; ++p) v[size_t(p)] = 2004;                  // cnt 12 within round 0
            for (int p = 70; p <= 85; ++p) v[size_t(p)] = 2005;                  // cnt 16 across 63|64|95|96 -> hot
            cmp(v, 1024, "round-boundary");
        }
        {   // every round fully one expert (32-lane unanimous), 4 rounds -> 4 groups cnt 32? no: M<=16 contract, use 16 pairs
            std::vector<int32_t> v(16); for (int p = 0; p < 16; ++p) v[size_t(p)] = (p < 8) ? 1 : 2; cmp(v, 4, "two-hot");
        }
        {   // hot bucket exactly 7 and exactly 16, plus cold 3..6 fillers (exercise cold_idx LPT order)
            std::vector<int32_t> v = {9,9,9,9,9,9,9, 1,1,1, 2,2,2,2, 3,3,3,3,3,3, 4,4, 5, 6, 7};
            cmp(v, 16, "hot+cold-lpt");
        }
        {   // first-seen order != expert-id order (ensures group order follows first-seen, not sorted by e)
            std::vector<int32_t> v = {50, 3, 50, 3, 50, 3, 50, 3, 50, 3, 50, 3};   // e50 then e3 alternate
            cmp(v, 64, "first-seen-order");
            std::vector<int32_t> v2 = {30, 20, 10, 30, 20, 10, 30, 20, 10, 1, 1, 1, 2, 2, 3};
            cmp(v2, 64, "first-seen-order-2");
        }
        {   // invalid ids: -1, E, E+7, INT32_MIN/MAX interspersed (must be skipped identically)
            std::vector<int32_t> v = gen_router(12, 10, 512, rng, 1.0);
            v[3] = -1; v[4] = 512; v[17] = 519; v[40] = INT32_MIN; v[41] = INT32_MAX; v[119] = -1; v[0] = -1;
            cmp(v, 512, "invalid-ids");
            std::vector<int32_t> v2 = {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3};  // 18 pairs (K may be < M)
            v2[5] = -1; v2[16] = 7;
            cmp(v2, 8, "invalid-ids-2");
        }
        {   // total_pairs > 272 is clamped by safe_pairs identically (320 pairs, 20 experts cycled -> cnt <= 14 after clamp)
            std::vector<int32_t> v(320); for (int p = 0; p < 320; ++p) v[size_t(p)] = p % 20; cmp(v, 32, "safe_pairs-clamp");
        }
        {   // E=1024 (max direct table) and E=1 (single expert)
            cmp(gen_router(16, 16, 1024, rng, 1.1), 1024, "E=1024");
            std::vector<int32_t> v(12, 0); cmp(v, 1, "E=1");
        }
    }
    // Documented boundary: a single expert with > 16 pairs (only reachable with within-row duplicate
    // experts, which top-k routers never emit) would make the legacy grouper open a 2nd group while the
    // parallel grouper keeps one -> the launch gate requires M <= 16 (always true for W100) and
    // distinct-per-row routing; verify the gate predicate itself.
    check(hf::nemochonk::w100_moe::kW100HotMaxM == 16, "W100 M gate is 16");
    {   // Boundary witness (outside the W100 contract): one expert with 17 pairs makes the LEGACY grouper open a
        // 2nd group (cnt cap 16) while the parallel grouper keeps one -> unreachable for M <= 16 with
        // distinct-per-row top-k routing (cnt <= M <= 16); the launch gate enforces M <= kW100HotMaxM.
        W100TwoBucketPlanDev l{}, q{};
        std::vector<int32_t> v(17, 0);
        build_two_bucket_plan_cpu(v.data(), 17, 4, l);
        build_two_bucket_plan_parallel_cpu(v.data(), 17, 4, q);
        check(l.num_hot == 1 && l.hot_cnt[0] == 16 && l.num_cold == 1 && l.cold_cnt[0] == 1, "legacy splits a 17-pair expert (16 + 1)");
        check(q.num_hot == 1 && q.num_cold == 0, "parallel grouper keeps one group (documented boundary, gated by M <= 16)");
    }
    std::printf("[T3] parallel grouper: %ld plan byte-equality cases vs legacy mirror, all identical\n", cases);
}

// ---------------------------------------------------------------------------
// [T4] FORCE_M8 / CAP_M4 policy
// ---------------------------------------------------------------------------
void test_force_m8_noop() {
    using hf::m56::resolve_verify_grp_max_m_policy;
    using hf::m56::resolve_moe_dispatch_mm;
    for (int M = 1; M <= 16; ++M) {
        for (int cap = 0; cap <= 1; ++cap) {
            for (int fast = 0; fast <= 1; ++fast) {
                const int f0 = resolve_verify_grp_max_m_policy(M, cap != 0, false, fast != 0);
                const int f1 = resolve_verify_grp_max_m_policy(M, cap != 0, true, fast != 0);
                if (cap == 0) check(f0 == f1, "FORCE_M8 is a no-op when CAP_M4=0 (live: CAP_M4=0 FORCE_M8=1)");
                check(f1 <= std::max(M, 1) && f1 <= 8, "grp_max_m is a per-expert group CAP, never a pass count");
            }
        }
        const int g = resolve_verify_grp_max_m_policy(M, false, true, false);
        check(g == std::min(M, 8), "grp_max_m(M) == min(M, 8) under live CAP_M4=0/FORCE_M8=1/M56=0");
    }
    check(resolve_verify_grp_max_m_policy(12, false, true, false) == 8, "M=12 -> grp_max_m=8 (no 8+4 split)");
    check(resolve_moe_dispatch_mm(8, false) == 8, "dispatch_mm(8) -> MAX_M=8 template");
    // FORCE_M8 only matters when CAP_M4=1 (legacy 4-cap at M=5..7).
    check(resolve_verify_grp_max_m_policy(6, true, false, false) == 4, "CAP_M4=1 alone caps M=6 to 4");
    check(resolve_verify_grp_max_m_policy(6, true, true, false) == 6, "CAP_M4=1 + FORCE_M8 restores M=6");
    std::printf("[T4] FORCE_M8: no-op at CAP_M4=0; grp_max_m(12)=8 is a per-expert cap, not a pass split\n");
}

// ---------------------------------------------------------------------------
// [T5] dot2 gate shared by all 5 moe_trellis_verify(_multi) sites
// ---------------------------------------------------------------------------
void test_dot2_m16_gate() {
    using hf::exl3_dot2_m16::use_hip_dot2_for_m;
    using hf::exl3_dot2_m16::select_fast_kernel_mcap;
    for (int M = 0; M <= 32; ++M) {
        check(!use_hip_dot2_for_m(0, M, true), "MMODE=0 disables dot2");
        const bool on = use_hip_dot2_for_m(1, M, true);
        check(on == (M >= 2 && M <= 16), "DOT2_M16=1: dot2 for M in [2..16]");
        const bool leg = use_hip_dot2_for_m(1, M, false);
        check(leg == (M >= 2 && M <= 8), "DOT2_M16=0: legacy M in [2..8]");
    }
    check(select_fast_kernel_mcap(12, true, false, true) == 16, "M=12 -> HIP_M_CAP=16 fast kernel");
    check(select_fast_kernel_mcap(12, true, false, false) == 0, "M=12 without M16 -> 0 (WMMA fallback)");
    std::printf("[T5] dot2 gate: M in [2..16] with NEFON_TRELLIS_VERIFY_DOT2_M16=1 (all 5 sites share this gate)\n");
}

// ---------------------------------------------------------------------------
// [T6] kv_stash_gather PCIe audit (CPU mirror of dsa_kv_stash_gather_kernel addressing)
// ---------------------------------------------------------------------------
void test_kv_gather_pcie_audit() {
    // Mirror of the kernel's per-entry validity/addressing (nemochonk_kernels.cu dsa_kv_stash_gather_kernel):
    //   e = m*topk_cap + k; n_sel = sparse ? min(counts[m], topk_cap) : seq_len; p = sparse ? idx[e] : k;
    //   phys_p = slot_base + p (remap); ok = p in [0,seq_len) && phys_p < kv_row_cap; 1 x 256-B row per valid entry.
    struct Row { int32_t seq_len; int32_t count; int32_t slot_base; std::vector<int32_t> idx; };
    const int B = 4, R = 3, M = B * R, TOPK = 2048, ROW_BYTES = 256, LAYERS = 8;
    std::mt19937_64 rng(7);
    long long entries = 0;
    std::unordered_set<long long> unique_phys;
    auto rows = std::vector<Row>(size_t(M));
    const int seq_len = 194000;  // W127 live avg ~194K tokens/slot
    for (int s = 0; s < B; ++s) {
        std::vector<int32_t> prev;
        for (int r = 0; r < R; ++r) {
            Row& row = rows[size_t(s * R + r)];
            row.seq_len = seq_len; row.count = TOPK; row.slot_base = s * 262144;
            // 3 consecutive draft rows of the same slot share ~90% of their top-K indices (W129 [M] premise).
            std::uniform_int_distribution<int32_t> pos(0, seq_len - 1);
            std::unordered_set<int32_t> used;
            row.idx.reserve(TOPK);
            if (r == 0 || prev.empty()) {
                while (int(row.idx.size()) < TOPK) { int32_t p = pos(rng); if (used.insert(p).second) row.idx.push_back(p); }
            } else {
                std::shuffle(prev.begin(), prev.end(), rng);
                const int keep = int(TOPK * 0.90);
                for (int i = 0; i < keep; ++i) { row.idx.push_back(prev[size_t(i)]); used.insert(prev[size_t(i)]); }
                while (int(row.idx.size()) < TOPK) { int32_t p = pos(rng); if (used.insert(p).second) row.idx.push_back(p); }
            }
            prev = row.idx;
        }
    }
    for (const Row& row : rows) {
        const int n_sel = (row.seq_len > TOPK) ? std::min(row.count, TOPK) : row.seq_len;
        for (int k = 0; k < n_sel; ++k) {
            const int32_t p = row.idx[size_t(k)];
            const long long phys = (long long)row.slot_base + p;
            const bool ok = (p >= 0 && p < row.seq_len && phys < 4LL * 262144);
            if (!ok) continue;
            ++entries;
            unique_phys.insert(phys);
        }
    }
    const double entry_mb = double(entries) * ROW_BYTES / 1e6;
    const double uniq_mb = double(unique_phys.size()) * ROW_BYTES / 1e6;
    const double dup_ratio = double(entries) / double(unique_phys.size());
    check(entries == (long long)M * TOPK, "M=12 x 2048 valid entries");
    check(unique_phys.size() < size_t(entries), "90% same-slot overlap => fewer unique phys rows than entries");
    check(dup_ratio > 2.2 && dup_ratio < 2.8, "~2.5x duplicate entries across the 3 same-slot rows");
    // The kernel performs 1 x 16-B PCIe read per ENTRY (no software dedup) and 5 redundant 4-B scalar loads
    // per thread (row_lens, prefix_lens, slot_phys_base, topk_counts, topk_idx).
    // W129 [M]: the gather+MQA stage is 1.45 ms/step. At the measured 16.5 GB/s scattered-256B PCIe rate the
    // wire can carry at most 1.45e-3 * 16.5e9 = 23.9 MB/step, i.e. <= 47% of the 50.3 MB of entries, which
    // matches the unique-phys working set (6.29 MB/layer << 96 MiB Infinity Cache; NEFON_KV_NATIVE_PIN_NONCOHERENT=1
    // => cacheable MTYPE). Conclusion [H]: duplicates are already absorbed on-die; software dedup ROI ~ 0.
    const double wire_max_mb = 1.45e-3 * 16.5e9 / 1e6;
    check(entry_mb * LAYERS > 50.0 && entry_mb * LAYERS < 51.0, "entries = ~50.3 MB/step (12 x 2048 x 256 B x 8)");
    check(uniq_mb * LAYERS < wire_max_mb, "unique bytes/step fit under the 1.45 ms PCIe wire budget");
    check(entry_mb * LAYERS > wire_max_mb, "entry bytes/step exceed the wire budget -> duplicates cannot all cross PCIe");
    std::printf("[T6] kv_stash_gather: entries/layer=%.2f MB unique/layer=%.2f MB dup=%.2fx; /step entries=%.1f MB unique=%.1f MB vs wire budget %.1f MB (1.45 ms @16.5 GB/s)\n",
                entry_mb, uniq_mb, dup_ratio, entry_mb * LAYERS, uniq_mb * LAYERS, wire_max_mb);
}

} // namespace

int main() {
    test_settings_registry();
    test_dead_bucket_predicates();
    test_parallel_grouper_plan_equality();
    test_force_m8_noop();
    test_dot2_m16_gate();
    test_kv_gather_pcie_audit();
    std::printf("[w130-b] %d checks run, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
