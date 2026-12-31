// Native-Linux pack / J: CPU test of include/graph_tail_fusion.hpp.
//   1. kernels are recognised by name, template arguments and parameter list, and by nothing less
//   2. make_tail copies every argument to the right place
//   3. random captured lists against an independent rule: after fusion and sorting, every pair of kernels that shares a written
//      buffer still runs in the original order, a fused update runs after everything it depends on and before everything that
//      depends on it, and only the projections it waits for may overlap it
#include "graph_tail_fusion.hpp"

#include <cstdio>
#include <random>

using namespace hf;
using namespace hf::any_order;
static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (++g_fail < 20) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

static const std::string kProj = "(float const*, __half const*, unsigned short const*, __half const*, __half const*, float*, float*, __half*, __half const*, float, "
                                 "int, int, int, int, int const*, int, hf::WideResTail, hf::LoraTail)";
static const std::string kUpd = "(unsigned short*, unsigned char*, float const*, float const*, float const*, float const*, float, float const*, float const*, float*, "
                                "float const*, float const*, float*, int, int, int, float, int const*)";
static TailRole role(const std::string& dem) { return tail_role(dem, parse_signature(dem)); }

static void test_names() {
    const std::string p = "void hf::exl3_splitk_f32_lds_kernel", u = "void hf::nemochonk::(anonymous namespace)::wide_res_write_and_dual_read_";
    CHECK(role(p + "<4, 8, true, false, true, true, false, true, 4>" + kProj) == TailRole::Producer, "projection");
    CHECK(role(p + "<6, 8, true, true, false, true, false, false, 0>" + kProj) == TailRole::Producer, "projection, M = 1");
    CHECK(role(p + "<4, 4, true, false, true, true, false, true, 4>" + kProj) == TailRole::None, "128 lanes per group");
    CHECK(role(p + "<4, 8, false, false, true, true, false, true, 4>" + kProj) == TailRole::None, "half output");
    CHECK(role(p + "<4, 8, true, false, true, false, false, true, 4>" + kProj) == TailRole::None, "no epilogue");
    CHECK(role(p + "<4, 8, true, false, true, true, true, true, 4>" + kProj) == TailRole::None, "activation in the epilogue");
    std::string other = kProj;
    other.replace(other.find("int, int, int, int,"), 19, "int, int, int, int, int,");
    CHECK(role(p + "<4, 8, true, false, true, true, false, true, 4>" + other) == TailRole::None, "another parameter list");
    CHECK(role("void hf::exl3_multi_splitk_f32_lds_kernel<8, false, 4, true, true, 4>" + kProj) == TailRole::None, "another kernel");
    CHECK(role(u + "rmsnorm_f4_fp24_kernel<3, false>" + kUpd) == TailRole::Update, "update");
    CHECK(role(u + "rmsnorm_f4_fp24_kernel<3, false, false>" + kUpd) == TailRole::Update, "update w94 3-arg LDS_BAR=false");
    CHECK(role(u + "rmsnorm_f4_fp24_kernel<3, false, true>" + kUpd) == TailRole::Update, "update w94 3-arg LDS_BAR=true");
    CHECK(role(u + "h3072_r3_fp24_kernel" + kUpd) == TailRole::Update, "fast update");
    CHECK(role(u + "h3072_r3_fp24_w94_kernel" + kUpd) == TailRole::Update, "fast update w94");
    CHECK(role(u + "rmsnorm_f4_fp24_kernel<3, true, true>" + kUpd) == TailRole::None, "CHECK_BOUNDS=true rejected");
    CHECK(role(u + "rmsnorm_f4_fp24_kernel<4, false, true>" + kUpd) == TailRole::None, "H = 4096 w94 rejected");
    CHECK(role(u + "rmsnorm_f4_fp24_kernel<4, false>" + kUpd) == TailRole::None, "H = 4096");
    std::string bad_upd = kUpd;
    bad_upd.replace(bad_upd.find("int, int, int,"), 14, "int, int, int, int,");
    CHECK(role(u + "h3072_r3_fp24_w94_kernel" + bad_upd) == TailRole::None, "w94 altered param list rejected");
    CHECK(role(u + "split_h_k1_fp24_kernel<true>" + kUpd) == TailRole::None, "split update");
    const Signature s = parse_signature(p + "<4, 8, true, false, true, true, false, true, 4>" + kProj);
    CHECK(s.bank_arg == 15 && !s.uses_globals && !s.opaque, "bank argument in front of the tails");
}

static void test_make_tail() {
    char b[16];
    void* q[13];
    for (int i = 0; i < 13; ++i) q[i] = b + i;
    float mf = 0.25f, eps = 1e-6f;
    int M = 3, H = 3072, R = 3;
    const void* none = nullptr;
    void* a[18] = {&q[0], &q[1], &q[2], &q[3], &q[4], &q[5], &mf, &q[6], &q[7], &q[8], &q[9], &q[10], &q[11], &M, &H, &R, &eps, &none};
    const TailInfo i = tail_info(TailRole::Update, a);
    CHECK(i.role == TailRole::Update && i.in[0] == b + 2 && i.in[1] == b + 3 && i.rows == 3, "tail_info of an update");
    uint32_t c = 0;
    const WideResTail t = make_tail(a, &c, 48);
    CHECK((void*)t.streams_hi == b && (void*)t.streams_lo == b + 1 && (void*)t.update == b + 2 && (void*)t.extra_update == b + 3 &&
          (void*)t.write_logit == b + 4 && (void*)t.retention_logit == b + 5 && (void*)t.read_logit1 == b + 6 && (void*)t.norm_w1 == b + 7 &&
          (void*)t.out1 == b + 8 && (void*)t.read_logit2 == b + 9 && (void*)t.norm_w2 == b + 10 && (void*)t.out2 == b + 11, "pointers");
    CHECK(t.max_forget == mf && t.eps == eps && t.rows == 3 && t.H == 3072 && t.total == 48 && t.arrivals == &c, "values");
    const void* stop = b;
    a[17] = &stop;
    const TailInfo i_es = tail_info(TailRole::Update, a);
    CHECK(i_es.role == TailRole::Update && i_es.early_stop == stop, "update records early stop pointer");
    a[17] = &none;
    R = 4;
    CHECK(tail_info(TailRole::Update, a).role == TailRole::None, "four streams");
}

struct Item { PlanItem p; TailInfo t; };
static bool clash(const PlanItem& a, const PlanItem& b) {
    if (!a.known || !b.known) return true;
    for (const Access& x : a.acc) for (const Access& y : b.acc) if ((x.write || y.write) && x.r.lo == y.r.lo) return true;
    return false;
}
// Only projections to the model width carry a residual update. Others may still carry a LoRA (graph_lora_fusion.hpp).
static void test_width() {
    char y[1];
    const auto one = [&](int N, int blocks) {
        std::vector<PlanItem> items(2);
        const Region r{0x1000, 0x2000};
        items[0].acc = {{r, true}};
        items[1].acc = {{r, false}, {Region{0x3000, 0x4000}, true}};
        std::vector<TailInfo> info(2);
        info[0].role = TailRole::Producer; info[0].out = y; info[0].rows = 4; info[0].blocks = blocks;
        info[1].role = TailRole::Update; info[1].in[0] = y; info[1].rows = 4;
        const auto f = find_tails(items, info);
        return N == 3072 ? f.size() == 1 && f[0].total == 24 : f.empty();
    };
    CHECK(one(3072, 24) && one(768, 6) && one(4096, 32), "width of the projection");
    const void* p[18] = {};
    const void* out = y;
    int M = 4, N = 768, kg = 4, K = 3072;
    void* a[18];
    for (int i = 0; i < 18; ++i) a[i] = &p[i];
    a[ProducerArgs::y_f32] = &out; a[ProducerArgs::M] = &M; a[ProducerArgs::N] = &N; a[ProducerArgs::k_grid] = &kg; a[11] = &K;
    TailInfo t = tail_info(TailRole::Producer, a);
    CHECK(t.role == TailRole::Producer && t.blocks == 6 && t.rows == 4 && t.out == y, "narrow projection");
    N = 700;
    CHECK(tail_info(TailRole::Producer, a).role == TailRole::None, "not a multiple of 128 columns");
}

static void test_random() {
    std::mt19937 g(11);
    long updates = 0, fused = 0, two = 0, beside = 0, saved = 0;
    for (int round = 0; round < 6000; ++round) {
        const int nreg = 4 + int(g() % 9), n = 6 + int(g() % 40), width = 1 + int(g() % 7);
        const auto region = [&](int r) { return Region{uintptr_t(0x100000 * (r + 1)), uintptr_t(0x100000 * (r + 1) + 0x1000)}; };
        std::vector<PlanItem> items;
        std::vector<TailInfo> info;
        std::vector<int> recent; // producers
        for (int i = 0; i < n; ++i) {
            PlanItem p;
            TailInfo t;
            p.threads = 1 + g() % 1000;
            const int kind = int(g() % 10);
            const auto acc = [&](int r, bool w) { p.acc.push_back({region(r), w}); };
            if (kind == 0 && g() % 4 == 0) p.known = false;
            else if (kind < 5) { // projection: reads something, writes its result to one of three addresses in a region
                const int r = int(g() % unsigned(nreg));
                acc(int(g() % unsigned(nreg)), false);
                acc(r, true);
                if (g() % 2) acc(int(g() % unsigned(nreg)), true); // partial sums
                t.role = TailRole::Producer;
                t.out = reinterpret_cast<const void*>(region(r).lo + 0x100 * (g() % 3));
                t.rows = 4;
                t.blocks = 24;
                recent.push_back(i);
            } else if (kind < 8 && !recent.empty()) { // update of one or two recent results
                t.role = TailRole::Update;
                t.rows = g() % 16 ? 4 : 3;
                const int k = 1 + int(g() % 2);
                for (int s = 0; s < k; ++s) {
                    const int back = int(g() % std::min<size_t>(recent.size(), 3));
                    t.in[s] = info[size_t(recent[recent.size() - 1 - size_t(back)])].out;
                    p.acc.push_back({Region{reinterpret_cast<uintptr_t>(t.in[s]) & ~uintptr_t(0xfff), (reinterpret_cast<uintptr_t>(t.in[s]) & ~uintptr_t(0xfff)) + 0x1000}, false});
                }
                acc(int(g() % unsigned(nreg)), true);
                if (g() % 2) acc(int(g() % unsigned(nreg)), true);
                if (g() % 2) acc(int(g() % unsigned(nreg)), false); // gates, norm weights
                ++updates;
            } else for (int k = 1 + int(g() % 3); k > 0; --k) acc(int(g() % unsigned(nreg)), g() % 3 == 0);
            items.push_back(p);
            info.push_back(t);
        }
        const std::vector<Fusion> f = find_tails(items, info);
        std::vector<int> origin;
        const std::vector<PlanItem> rest = apply_tails(items, info, f, origin);
        const LevelPlan plan = plan_levels(rest, width);
        CHECK(plan.order.size() + f.size() == items.size(), "lost a kernel");
        // group and position of every original item
        std::vector<int> group(items.size(), -1), pos(items.size(), -1);
        int now = 0;
        for (size_t k = 0; k < plan.order.size(); ++k) {
            now += plan.barrier[k];
            const size_t i = size_t(origin[size_t(plan.order[k])]);
            CHECK(group[i] < 0, "launched twice");
            group[i] = now;
            pos[i] = int(k);
        }
        std::vector<int> crew_of(items.size(), -1); // producer -> its update
        for (const Fusion& x : f) {
            ++fused;
            const size_t u = size_t(x.update), l = size_t(x.last);
            CHECK(group[u] < 0, "a fused update is still launched");
            group[u] = group[l];
            CHECK(crew_of[l] < 0, "producer used twice");
            crew_of[l] = x.update;
            CHECK(info[l].out == info[u].in[0] || info[l].out == info[u].in[1], "wrong producer");
            CHECK(info[l].rows == info[u].rows && (x.first < 0 || info[size_t(x.first)].rows == info[u].rows), "different number of rows");
            int total = 24;
            if (x.first >= 0) {
                const size_t e = size_t(x.first);
                ++two;
                CHECK(crew_of[e] < 0, "producer used twice");
                crew_of[e] = x.update;
                total += 24;
                beside += group[e] == group[l];
                group[u] = std::max(group[u], group[e]);
                CHECK(info[e].out == info[u].in[0] || info[e].out == info[u].in[1], "wrong producer");
            }
            CHECK(x.total == total, "blocks to wait for");
        }
        for (size_t i = 0; i < items.size(); ++i)
            for (size_t j = i + 1; j < items.size(); ++j) {
                if (!clash(items[i], items[j])) continue;
                const bool own = crew_of[i] == int(j); // j is the update that runs after everything i does, in the same group or later
                CHECK(own ? group[i] <= group[j] : group[i] < group[j], "round %d: %zu (group %d) must be finished before %zu (group %d), width %d", round, i,
                      group[i], j, group[j], width);
            }
        saved += plan_levels(items, width).levels - plan.levels;
    }
    std::printf("random lists: %ld updates, %ld fused, %ld of them with two projections, %ld times both in one group, %ld barriers saved\n", updates, fused, two,
                beside, saved);
    CHECK(fused > 3000 && two > 300 && beside > 50 && saved > 0, "the test does not reach the interesting cases");
}

static void test_early_stop_fusion() {
    int32_t es_a = 0, es_b = 0;
    // 8-case d_early_stop truth table (direct predicate + end-to-end find_tails() via tail_info())
    CHECK( tail_early_stop_compatible(nullptr, nullptr, false, nullptr), "Base single (null, null) must pass");
    CHECK( tail_early_stop_compatible(nullptr, nullptr, true,  nullptr), "Base dual (null, null, null) must pass");
    CHECK( tail_early_stop_compatible(&es_a,   nullptr, false, &es_a),   "V4 single matching es_a must pass");
    CHECK( tail_early_stop_compatible(&es_a,   &es_a,   true,  &es_a),   "V4 dual matching es_a must pass");
    CHECK(!tail_early_stop_compatible(&es_a,   nullptr, false, nullptr), "Mismatched producer es_a vs update null MUST fail closed");
    CHECK(!tail_early_stop_compatible(nullptr, nullptr, false, &es_a),   "Mismatched producer null vs update es_a MUST fail closed");
    CHECK(!tail_early_stop_compatible(&es_a,   &es_b,   true,  &es_a),   "Mismatched dual producer es_a/es_b MUST fail closed");
    CHECK(!tail_early_stop_compatible(&es_a,   nullptr, true,  &es_a),   "Dual producer with one null MUST fail closed");

    const auto make_prod_info = [](const void* y, const void* es) {
        const void* dummy[18] = {};
        int M = 4, K = 3072, N = 3072, kg = 8;
        void* a[18];
        for (int i = 0; i < 18; ++i) a[i] = &dummy[i];
        a[ProducerArgs::y_f32] = &y;
        a[ProducerArgs::M] = &M;
        a[ProducerArgs::N] = &N;
        a[ProducerArgs::k_grid] = &kg;
        a[11] = &K;
        a[ProducerArgs::d_early_stop] = &es;
        return tail_info(TailRole::Producer, a);
    };
    const auto make_upd_info = [](const void* u0, const void* u1, const void* es) {
        char buf[16]{};
        void* ptrs[12];
        for (int i = 0; i < 12; ++i) ptrs[i] = buf + i;
        float mf = 0.25f, eps = 1e-6f;
        int M = 4, H = 3072, R = 3;
        void* a[18] = {&ptrs[0], &ptrs[1], &u0, &u1, &ptrs[4], &ptrs[5], &mf, &ptrs[6], &ptrs[7], &ptrs[8],
                       &ptrs[9], &ptrs[10], &ptrs[11], &M, &H, &R, &eps, &es};
        return tail_info(TailRole::Update, a);
    };
    const auto run_case = [&](const void* p0_es, const void* p1_es, bool has_p1, const void* upd_es,
                              bool write_es_between_prods = false) {
        const Region r0{0x10000, 0x11000}, r1{0x20000, 0x21000}, rw{0x30000, 0x31000};
        const void* y0 = reinterpret_cast<const void*>(r0.lo);
        const void* y1 = reinterpret_cast<const void*>(r1.lo);
        std::vector<PlanItem> items;
        std::vector<TailInfo> info;
        auto es_reg = [](const void* p) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
            return Region{addr, addr + sizeof(int32_t)};
        };
        if (has_p1) {
            PlanItem p;
            p.acc = {{r1, true}};
            if (p1_es) p.acc.push_back({es_reg(p1_es), false});
            items.push_back(p);
            info.push_back(make_prod_info(y1, p1_es));
            if (write_es_between_prods && upd_es) {
                PlanItem w;
                w.acc = {{es_reg(upd_es), true}};
                items.push_back(w);
                info.push_back(TailInfo{});
            }
        }
        {
            PlanItem p;
            p.acc = {{r0, true}};
            if (p0_es) p.acc.push_back({es_reg(p0_es), false});
            items.push_back(p);
            info.push_back(make_prod_info(y0, p0_es));
        }
        {
            PlanItem u;
            u.acc = {{r0, false}, {rw, true}};
            if (has_p1) u.acc.push_back({r1, false});
            if (upd_es) u.acc.push_back({es_reg(upd_es), false});
            items.push_back(u);
            info.push_back(make_upd_info(y0, has_p1 ? y1 : nullptr, upd_es));
        }
        return find_tails(items, info).size() == 1;
    };

    CHECK( run_case(nullptr, nullptr, false, nullptr), "e2e Base single (null, null)");
    CHECK( run_case(nullptr, nullptr, true,  nullptr), "e2e Base dual (null, null, null)");
    CHECK( run_case(&es_a,   nullptr, false, &es_a),   "e2e V4 single matching es_a");
    CHECK( run_case(&es_a,   &es_a,   true,  &es_a),   "e2e V4 dual matching es_a");
    CHECK(!run_case(&es_a,   nullptr, false, nullptr), "e2e mismatched single es_a vs null");
    CHECK(!run_case(nullptr, nullptr, false, &es_a),   "e2e mismatched single null vs es_a");
    CHECK(!run_case(&es_a,   &es_b,   true,  &es_a),   "e2e mismatched dual es_a/es_b");
    CHECK(!run_case(&es_a,   nullptr, true,  &es_a),   "e2e dual with one null");
    CHECK(!run_case(&es_a,   &es_a,   true,  &es_a, true), "e2e dual with intervening *d_early_stop write MUST fail closed");
}

int main() {
    test_names();
    test_make_tail();
    test_width();
    test_early_stop_fusion();
    test_random();
    std::printf("%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail != 0;
}
