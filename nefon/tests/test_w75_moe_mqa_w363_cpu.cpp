// Wave-75 Track 1 standalone CPU verification test (ASan/UBSan safe, 0% GPU).
// Covers:
//   1. Arg::W363Fp8 signature classification, collect_accesses (count=0..8, null ue8m0, allow_w363=false,
//      out-of-bounds count, unknown buffer fail-closed), and plan_levels() barrier elision vs legacy opaque.
//   2. cnt-descending unique-expert warp-ballot sort (2-bank / 4-bank / 9-bank) + persistent snake pairing bijection.
//   3. W1 V2 s_x swizzle (XOR-2 + dst_col_u2) bijection verifying ds_load_b64 yields exact (w[l4], w[l4+4]).
//   4. DSA MQA multi-warp head-parallel online softmax merge + exp2f(q*scale*log2(e)) parity vs FP32 expf (<= 1e-4)
//      and SPLIT_KV m_store = m_log2 * ln(2) compatibility with natural-log split_reduce.

#include "graph_any_order.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace hf::any_order;

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            ++g_fail;                                                                           \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                    \
            std::printf(__VA_ARGS__);                                                           \
            std::printf("\n");                                                                  \
        }                                                                                       \
    } while (0)

struct TestW363Proj {
    const uint8_t* W;
    const uint8_t* ue8m0;
    const float* x;
    float* y;
    int N;
    int K;
    int block0;
    uint32_t flags;
};

struct TestW363Args {
    TestW363Proj p[kW363Fp8MultiMax];
    int count;
    float clamp_scale;
};

static_assert(sizeof(TestW363Proj) == kW363Fp8ProjBytes);
static_assert(offsetof(TestW363Proj, y) == kW363Fp8ProjYOff);
static_assert(offsetof(TestW363Args, count) == kW363Fp8CountOff);
static_assert(sizeof(TestW363Args) == kW363Fp8ArgsBytes);

static void test_w363_graph_any_order() {
    const char* dem =
        "void hf::nemochonk::(anonymous namespace)::w363_fp8_linear_multi_decode_kernel<true, 4>"
        "(hf::nemochonk::(anonymous namespace)::W363Fp8Args, int const*)";
    const Signature sig = parse_signature(dem);
    CHECK(!sig.opaque && !sig.uses_globals && sig.args.size() == 2,
          "w363 signature opaque=%d globals=%d args=%zu", sig.opaque, sig.uses_globals, sig.args.size());
    CHECK(sig.args[0] == Arg::W363Fp8 && sig.args[1] == Arg::Read, "w363 arg kinds");

    alignas(16) static uint8_t arena[8192];
    RegionTable tbl;
    for (int i = 0; i < 8; ++i) tbl.add(arena + i * 1024, 1024);
    auto resolve = [&](const void* p, Region& out) { return tbl.find(p, out); };

    const uint8_t* W0 = arena + 0;
    const uint8_t* S0 = arena + 1024;
    const float* X0 = reinterpret_cast<const float*>(arena + 2048);
    float* Y0 = reinterpret_cast<float*>(arena + 3072);
    const uint8_t* W1 = arena + 4096;
    float* Y1 = reinterpret_cast<float*>(arena + 5120);
    const int32_t* stop = nullptr;

    TestW363Args args{};
    args.count = 2;
    args.p[0] = TestW363Proj{W0, S0, X0, Y0, 128, 256, 0, 1u};
    args.p[1] = TestW363Proj{W1, nullptr, X0, Y1, 64, 256, 32, 0u};

    std::vector<Access> acc;
    void* kargs[] = {&args, &stop};
    CHECK(collect_accesses(sig, kargs, resolve, acc, true), "w363 valid collect_accesses");
    CHECK(acc.size() == 7, "expected 7 accesses (W0,S0,X0,Y0,W1,X0,Y1; S1=null, stop=null), got %zu", acc.size());
    CHECK(!acc[0].write && !acc[1].write && !acc[2].write && acc[3].write && !acc[4].write && !acc[5].write && acc[6].write,
          "w363 read/write flags");

    // allow_w363=false (NEFON_GRAPH_W363_KNOWN=0) must fail closed.
    CHECK(!collect_accesses(sig, kargs, resolve, acc, false), "w363 allow_w363=false must fail closed");

    // Out-of-bounds count must fail closed.
    args.count = static_cast<int>(kW363Fp8MultiMax) + 1;
    CHECK(!collect_accesses(sig, kargs, resolve, acc, true), "w363 count>8 must fail closed");
    args.count = -1;
    CHECK(!collect_accesses(sig, kargs, resolve, acc, true), "w363 count<0 must fail closed");

    // Unknown pointer must fail closed.
    uint8_t external_buf[16]{};
    args.count = 1;
    args.p[0].W = external_buf;
    CHECK(!collect_accesses(sig, kargs, resolve, acc, true), "w363 external ptr must fail closed");

    // Max count = 8 valid.
    args.count = static_cast<int>(kW363Fp8MultiMax);
    for (int i = 0; i < args.count; ++i) {
        args.p[i] = TestW363Proj{W0, S0, X0, Y0, 64, 128, i * 16, 1u};
    }
    CHECK(collect_accesses(sig, kargs, resolve, acc, true) && acc.size() == 32, "w363 count=8 valid");

    // plan_levels: disjoint mixer projection can overlap w363 when known=true, but NOT when known=false.
    std::vector<PlanItem> items_known(3);
    items_known[0] = PlanItem{{{{reinterpret_cast<uintptr_t>(arena + 6144), reinterpret_cast<uintptr_t>(arena + 7168)}, true}}, true, 4096};
    items_known[1] = PlanItem{
        {{{reinterpret_cast<uintptr_t>(W0), reinterpret_cast<uintptr_t>(W0 + 1024)}, false},
         {{reinterpret_cast<uintptr_t>(Y0), reinterpret_cast<uintptr_t>(Y0) + 1024}, true}},
        true, 4864};
    items_known[2] = PlanItem{{{{reinterpret_cast<uintptr_t>(arena + 7168), reinterpret_cast<uintptr_t>(arena + 8192)}, true}}, true, 1024};
    const LevelPlan lp_known = plan_levels(items_known, 8);
    CHECK(lp_known.levels == 1, "known w363 overlaps disjoint siblings (got %d levels)", lp_known.levels);

    std::vector<PlanItem> items_opaque = items_known;
    items_opaque[1].known = false;
    items_opaque[1].acc.clear();
    const LevelPlan lp_opaque = plan_levels(items_opaque, 8);
    CHECK(lp_opaque.levels == 3, "opaque w363 forces 3 levels (got %d levels)", lp_opaque.levels);
}

static void simulate_sort_cnt_desc(const std::vector<int>& topk_ids, int E, int max_group_m) {
    constexpr int MAX_PAIRS = 272;
    const int safe_pairs = std::min<int>(static_cast<int>(topk_ids.size()), MAX_PAIRS);
    std::vector<int> uniq_e, uniq_cnt;
    for (int p = 0; p < safe_pairs; ++p) {
        const int e = topk_ids[p];
        if (e < 0 || e >= E) continue;
        int found = -1;
        for (size_t u = 0; u < uniq_e.size(); ++u) {
            if (uniq_e[u] == e && uniq_cnt[u] < max_group_m) {
                found = static_cast<int>(u);
                ++uniq_cnt[u];
                break;
            }
        }
        if (found < 0 && uniq_e.size() < MAX_PAIRS) {
            uniq_e.push_back(e);
            uniq_cnt.push_back(1);
        }
    }
    const int num_u = static_cast<int>(uniq_e.size());
    const int c_hi = std::min(max_group_m, 8);
    std::vector<int> sorted_idx(num_u, -1), m_idx, u1_e;
    int ns = 0, nm = 0;
    for (int u = 0; u < num_u; ++u) {
        if (uniq_cnt[u] == 1) u1_e.push_back(uniq_e[u]);
    }
    for (int c = c_hi; c >= 1; --c) {
        for (int b = 0; b < (num_u + 31) / 32; ++b) {
            uint32_t mask = 0u;
            for (int l = 0; l < 32; ++l) {
                const int u = b * 32 + l;
                if (u < num_u && uniq_cnt[u] == c) mask |= (1u << l);
            }
            for (int l = 0; l < 32; ++l) {
                const int u = b * 32 + l;
                if (u < num_u && uniq_cnt[u] == c) {
                    const uint32_t lower = (1u << l) - 1u;
                    const int rank = __builtin_popcount(mask & lower);
                    sorted_idx[ns + rank] = u;
                    if (c >= 2 && (nm + rank) < (MAX_PAIRS / 2)) {
                        if (static_cast<int>(m_idx.size()) <= nm + rank) m_idx.resize(nm + rank + 1, -1);
                        m_idx[nm + rank] = u;
                    }
                }
            }
            const int pop = __builtin_popcount(mask);
            ns += pop;
            if (c >= 2) nm += pop;
        }
    }
    CHECK(ns == num_u, "ns=%d != num_u=%d", ns, num_u);
    std::vector<bool> seen(num_u, false);
    for (int i = 0; i < num_u; ++i) {
        const int u = sorted_idx[i];
        CHECK(u >= 0 && u < num_u && !seen[u], "sorted_idx not a bijection");
        seen[u] = true;
        if (i > 0) {
            const int prev_u = sorted_idx[i - 1];
            CHECK(uniq_cnt[prev_u] >= uniq_cnt[u], "not descending by cnt");
            if (uniq_cnt[prev_u] == uniq_cnt[u]) CHECK(prev_u < u, "tie break not stable");
        }
    }
    CHECK(static_cast<int>(u1_e.size()) + nm == num_u, "n1 + nm != num_u");
    for (int i = 1; i < static_cast<int>(m_idx.size()); ++i) {
        CHECK(uniq_cnt[m_idx[i - 1]] >= uniq_cnt[m_idx[i]] && uniq_cnt[m_idx[i]] >= 2, "uniq_m_idx not desc >=2");
    }
}

static void test_sort_and_snake() {
    std::mt19937 rng(7501);
    for (int pairs : {1, 20, 40, 64, 96, 128, 200, 272}) {
        std::vector<int> ids(pairs);
        for (int t = 0; t < 25; ++t) {
            for (int& x : ids) x = static_cast<int>(rng() % 32);
            const int max_gm = (pairs <= 64) ? 4 : 8;
            simulate_sort_cnt_desc(ids, 512, max_gm);
        }
    }
    // Persistent snake bijection test across typical and ragged (total_uk, step_uk) pairs.
    for (int step_uk : {1, 48, 96, 128}) {
        for (int total_uk : {1, 32, 96, 128, 129, 192, 256, 300, 511}) {
            std::vector<int> seen(total_uk, 0);
            for (int uk = 0; uk < total_uk; ++uk) {
                int uk_eff = uk;
                const int pass_idx = uk / step_uk;
                if (pass_idx & 1) {
                    const int base_pass = pass_idx * step_uk;
                    const int pass_end = std::min(base_pass + step_uk, total_uk);
                    uk_eff = (pass_end - 1) - (uk - base_pass);
                }
                CHECK(uk_eff >= 0 && uk_eff < total_uk, "snake OOB");
                ++seen[uk_eff];
            }
            for (int uk = 0; uk < total_uk; ++uk) CHECK(seen[uk] == 1, "snake duplicate/miss");
            if (step_uk == 128 && total_uk == 192) {
                // CTA 0 runs uk=0 (heaviest) and uk=128 -> uk_eff=191 (lightest)!
                const int uk_pass1 = 128;
                const int eff1 = (192 - 1) - (uk_pass1 - 128);
                CHECK(eff1 == 191, "snake CTA0 pair expected 191, got %d", eff1);
            }
        }
    }
}

static void test_sx_b64_swizzle() {
    // Verify Step A XOR-2 shuffle + dst_col_u2 produces exact (w[l4], w[l4+4]) for ds_load_b64.
    constexpr int L = 768;
    constexpr int ROW_U32 = L / 2;
    constexpr int ROW_U2 = L / 4;
    std::vector<uint32_t> src(ROW_U32);
    for (int i = 0; i < ROW_U32; ++i) src[i] = 0x10000u + static_cast<uint32_t>(i);
    std::vector<std::array<uint32_t, 2>> lds(ROW_U2);

    const int k_blks = L >> 7;
    for (int kb = 0; kb < k_blks; ++kb) {
        std::array<std::array<uint32_t, 2>, 32> v{};
        for (int lane = 0; lane < 32; ++lane) {
            const int col_u2 = (kb << 5) + lane;
            v[lane] = {src[col_u2 * 2], src[col_u2 * 2 + 1]};
        }
        for (int lane = 0; lane < 32; ++lane) {
            const int col_u2 = (kb << 5) + lane;
            const int mate_lane = lane ^ 2;
            const uint32_t mate = (mate_lane & 2) ? v[mate_lane][0] : v[mate_lane][1];
            const std::array<uint32_t, 2> swz_v = (lane & 2) ? std::array<uint32_t, 2>{mate, v[lane][1]}
                                                             : std::array<uint32_t, 2>{v[lane][0], mate};
            const int dst_col_u2 = (col_u2 & ~3) | ((lane & 1) << 1) | ((lane >> 1) & 1);
            lds[dst_col_u2] = swz_v;
        }
    }

    const uint32_t* lds_u32 = &lds[0][0];
    const int n_kt = L / 16;
    for (int kt = 0; kt < n_kt; ++kt) {
        for (int lane = 0; lane < 32; ++lane) {
            const int l4 = lane & 3;
            const int off = kt * 8 + l4 * 2;
            CHECK(lds_u32[off] == src[kt * 8 + l4], "swz b0 mismatch kt=%d lane=%d", kt, lane);
            CHECK(lds_u32[off + 1] == src[kt * 8 + l4 + 4], "swz b1 mismatch kt=%d lane=%d", kt, lane);
        }
    }
}

static void test_mqa_par_exp2f_parity() {
    constexpr int D = 256;
    constexpr int N_SEL = 197; // deliberately non-multiple of 8
    constexpr float kScale = 0.0625f;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> q(D), k(N_SEL * D), v(N_SEL * D);
    for (float& x : q) x = nd(rng);
    for (float& x : k) x = nd(rng);
    for (float& x : v) x = nd(rng);

    // Reference: single-pass natural expf
    float m_ref = -FLT_MAX, l_ref = 0.0f;
    std::vector<float> o_ref(D, 0.0f);
    for (int t = 0; t < N_SEL; ++t) {
        float p = 0.0f;
        for (int d = 0; d < D; ++d) p += q[d] * kScale * k[t * D + d];
        const float mn = std::max(m_ref, p);
        const float al = (l_ref > 0.0f) ? std::exp(m_ref - mn) : 0.0f;
        const float pw = std::exp(p - mn);
        l_ref = l_ref * al + pw;
        for (int d = 0; d < D; ++d) o_ref[d] = o_ref[d] * al + pw * v[t * D + d];
        m_ref = mn;
    }
    for (float& x : o_ref) x /= l_ref;

    // Test WARPS_PER_HEAD in {1, 2, 4, 8} and NUM_SPLITS in {1, 4} with exp2f + ln2 split_m store.
    for (int wph : {1, 2, 4, 8}) {
        for (int num_splits : {1, 4}) {
            std::vector<float> split_m(num_splits, -FLT_MAX), split_l(num_splits, 0.0f);
            std::vector<std::vector<float>> split_o(num_splits, std::vector<float>(D, 0.0f));
            for (int sp = 0; sp < num_splits; ++sp) {
                const int k0 = static_cast<int>((static_cast<int64_t>(N_SEL) * sp) / num_splits);
                const int k1 = static_cast<int>((static_cast<int64_t>(N_SEL) * (sp + 1)) / num_splits);
                std::vector<float> mw(wph, -FLT_MAX), lw(wph, 0.0f);
                std::vector<std::vector<float>> ow(wph, std::vector<float>(D, 0.0f));
                for (int w = 0; w < wph; ++w) {
                    for (int t = k0 + w; t < k1; t += wph) {
                        float p = 0.0f;
                        for (int d = 0; d < D; ++d) p += (q[d] * (kScale * kLog2E)) * k[t * D + d];
                        const float mn = std::max(mw[w], p);
                        const float al = (lw[w] > 0.0f) ? std::exp2(mw[w] - mn) : 0.0f;
                        const float pw = std::exp2(p - mn);
                        lw[w] = lw[w] * al + pw;
                        for (int d = 0; d < D; ++d) ow[w][d] = ow[w][d] * al + pw * v[t * D + d];
                        mw[w] = mn;
                    }
                }
                float mt = -FLT_MAX;
                for (int w = 0; w < wph; ++w) if (lw[w] > 0.0f) mt = std::max(mt, mw[w]);
                float lt = 0.0f;
                for (int w = 0; w < wph; ++w) {
                    if (lw[w] <= 0.0f) continue;
                    const float sc = std::exp2(mw[w] - mt);
                    lt += lw[w] * sc;
                    for (int d = 0; d < D; ++d) split_o[sp][d] += sc * ow[w][d];
                }
                split_m[sp] = (lt > 0.0f) ? (mt * kLn2) : -FLT_MAX;
                split_l[sp] = lt;
            }
            // Emulate dsa_mqa_split_reduce_d256_kernel (natural expf!)
            float m_tot = -FLT_MAX;
            for (int sp = 0; sp < num_splits; ++sp) if (split_l[sp] > 0.0f) m_tot = std::max(m_tot, split_m[sp]);
            float l_tot = 0.0f;
            std::vector<float> o_got(D, 0.0f);
            for (int sp = 0; sp < num_splits; ++sp) {
                if (split_l[sp] <= 0.0f) continue;
                const float sc = std::exp(split_m[sp] - m_tot);
                l_tot += split_l[sp] * sc;
                for (int d = 0; d < D; ++d) o_got[d] += sc * split_o[sp][d];
            }
            float max_err = 0.0f;
            for (int d = 0; d < D; ++d) max_err = std::max(max_err, std::fabs(o_got[d] / l_tot - o_ref[d]));
            CHECK(max_err <= 1e-4f, "MQA wph=%d splits=%d max_err=%g", wph, num_splits, max_err);
        }
    }
}

int main() {
    test_w363_graph_any_order();
    test_sort_and_snake();
    test_sx_b64_swizzle();
    test_mqa_par_exp2f_parity();
    std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
