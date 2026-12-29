// Native-Linux pack / L: CPU test of include/graph_lora_fusion.hpp.
//   1. the LoRA kernels are recognised by name, template arguments and parameter list, and by nothing less
//   2. every argument ends up in the right field
//   3. random captured lists against an independent rule: after fusion and sorting every kernel still sees the data it saw before.
//      Stage 1 may only run beside its own projection, and stage 2 only beside the rest of that projection, on other bytes
#include "graph_lora_fusion.hpp"

#include <cstdio>
#include <map>
#include <random>
#include <set>

using namespace hf;
using namespace hf::any_order;
static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (++g_fail < 20) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

static const std::string kNs = "void hf::nemochonk::(anonymous namespace)::", kTables = "(hf::nemochonk::RuntimeLoRASlotDesc const*, "
                               "hf::nemochonk::RuntimeLoRASlotDesc const*, hf::nemochonk::RuntimeLoRASlotDesc const* const*, int, float const*, float*, ";
static const std::string kS1 = kNs + "runtime_lora_3slot_stage1_mtiled_shfl_kernel", kS1p = kTables + "int, int, int, unsigned char const*, int const*)";
static const std::string kS2 = kNs + "runtime_lora_3slot_stage2_mtiled_bt_kernel", kS2p = kTables + "int, int, int, int, float, unsigned char const*, int const*)";
static const std::string kRw = "void hf::nemochonk::runtime_lora_3slot_stage2_decode_relu2_wht128_kernel",
                         kRwp = kTables + "__half const*, __half*, int, int, int, float, unsigned char const*)";
static const std::string kI1 = "hf::nemochonk::runtime_lora_i8_stage1_kernel",
                         kI1p = "(hf::nemochonk::RuntimeLoRAInt8SlotDesc const*, int, float const*, float*, int, int, int, unsigned char const*)";
static const std::string kI2 = "void hf::nemochonk::runtime_lora_i8_stage2_kernel",
                         kI2p = "(hf::nemochonk::RuntimeLoRAInt8SlotDesc const*, int, float const*, float*, int, int, int, int, unsigned char const*)";
static const std::string kIr = "hf::nemochonk::runtime_lora_i8_stage2_relu2_wht128_kernel",
                         kIrp = "(hf::nemochonk::RuntimeLoRAInt8SlotDesc const*, int, float const*, float*, __half const*, __half*, int, int, int, float, unsigned char const*)";
static const LoraLayout* layout(const std::string& dem) { return lora_layout(dem, parse_signature(dem)); }

static void test_names() {
    const auto is = [](const std::string& dem, LoraRole role, int kind) {
        const LoraLayout* l = layout(dem);
        return l && l->role == role && l->kind == kind && !parse_signature(dem).opaque;
    };
    CHECK(is(kS1 + "<128, 8, true>" + kS1p, LoraRole::Stage1, 0), "stage 1, M = 2 to 8");
    CHECK(is(kS1 + "<128, 1, true>" + kS1p, LoraRole::Stage1, 0), "stage 1, M = 1, narrow");
    CHECK(is(kS1 + "<256, 1, true>" + kS1p, LoraRole::Stage1, LoraTail::Wide), "stage 1, M = 1, wide");
    CHECK(is(kS2 + "<64, 64, false>" + kS2p, LoraRole::Stage2, 0) && is(kS2 + "<32, 64, false>" + kS2p, LoraRole::Stage2, 0), "stage 2");
    CHECK(is(kRw + "<true, 64>" + kRwp, LoraRole::Stage2, LoraTail::Relu2Wht | LoraTail::KeepAct), "stage 2 with activation and WHT");
    CHECK(is(kRw + "<false, 64>" + kRwp, LoraRole::Stage2, LoraTail::Relu2Wht), "the same without keeping the activation");
    CHECK(is(kI1 + kI1p, LoraRole::Stage1, LoraTail::Int8) && is(kI2 + "<64>" + kI2p, LoraRole::Stage2, LoraTail::Int8), "INT8");
    CHECK(is(kIr + kIrp, LoraRole::Stage2, LoraTail::Int8 | LoraTail::Relu2Wht | LoraTail::KeepAct), "INT8 with activation and WHT");
    CHECK(!layout(kS1 + "<128, 8, false>" + kS1p), "scalar sums");
    CHECK(!layout(kS1 + "<256, 8, true>" + kS1p) && !layout(kS1 + "<128, 8, true, true>" + kS1p) && !layout(kS1 + "<128, 8>" + kS1p), "other template arguments");
    CHECK(!layout(kS2 + "<64, 512, false>" + kS2p) && !layout(kS2 + "<64, 64, true>" + kS2p) && !layout(kI2 + "<512>" + kI2p), "large ranks, activation in stage 2");
    CHECK(!layout(kS1 + "<128, 8, true>" + kS2p) && !layout(kI1 + kI2p), "another parameter list");
    CHECK(!layout(kNs + "my_runtime_lora_3slot_stage1_mtiled_shfl_kernel<128, 8, true>" + kS1p) && !layout(kI1 + "_v2" + kI1p), "a longer name");
}

static void test_args() {
    char b[16];
    const void* q[9];
    for (int i = 0; i < 9; ++i) q[i] = b + i;
    int slot = 5, M = 3, in = 3072, out = 4096, stride = 40, ystride = 0;
    float clamp = 4.0f;
    const void* none = nullptr;
    void* s1[] = {&q[0], &q[1], &q[2], &slot, &q[3], &q[4], &M, &in, &stride, &q[5], &none};
    void* rw[] = {&q[0], &q[1], &q[2], &slot, &q[4], &q[6], &q[7], &q[8], &M, &out, &stride, &clamp, &q[5]};
    void* s2[] = {&q[0], &q[1], &q[2], &slot, &q[4], &q[6], &M, &out, &stride, &ystride, &clamp, &q[5], &none};
    const LoraPart a = lora_part(layout(kS1 + "<128, 8, true>" + kS1p), s1), r = lora_part(layout(kRw + "<true, 64>" + kRwp), rw),
                   p = lora_part(layout(kS2 + "<64, 64, false>" + kS2p), s2);
    CHECK(a.role == LoraRole::Stage1 && r.role == LoraRole::Stage2 && p.role == LoraRole::Stage2, "roles");
    CHECK(a.h_arg == 5 && r.h_arg == 4 && p.h_arg == 4, "position of the buffer between the stages");
    uint32_t c[2];
    float h[1];
    const LoraTail t = make_lora(a, r, &c[0], &c[1], h);
    CHECK(t.table[0] == b && t.table[1] == b + 1 && t.table[2] == b + 2 && (const void*)t.x == b + 3 && (void*)t.y == b + 6 && t.w2_suh == b + 7 &&
          t.rotated == b + 8 && (const void*)t.phase == b + 5 && t.h == h && t.arrivals == &c[0] && t.groups_done == &c[1], "pointers");
    CHECK(t.slot == 5 && t.M == 3 && t.in_dim == 3072 && t.out_dim == 4096 && t.stride == 40 && t.clamp == 4.0f && t.groups == 20 &&
          t.kind == (LoraTail::Relu2Wht | LoraTail::KeepAct), "values");
    const void* i8t = b;
    void* i1[] = {&i8t, &slot, &q[3], &q[4], &M, &in, &stride, &q[5]};
    void* i2[] = {&i8t, &slot, &q[4], &q[6], &q[7], &q[8], &M, &out, &stride, &clamp, &q[5]};
    const LoraTail u = make_lora(lora_part(layout(kI1 + kI1p), i1), lora_part(layout(kIr + kIrp), i2), &c[0], &c[1], h);
    CHECK(u.table[0] == b && !u.table[1] && !u.table[2] && u.groups == 10 && u.clamp == 4.0f && (u.kind & LoraTail::Int8), "INT8");
    const auto refused = [&](auto&& change, auto&& back) {
        change();
        const bool none_left = lora_part(layout(kS2 + "<64, 64, false>" + kS2p), s2).role == LoraRole::None;
        back();
        return none_left;
    };
    const void* stop = b;
    CHECK(refused([&] { s2[12] = &stop; }, [&] { s2[12] = &none; }), "early stop flag");
    CHECK(refused([&] { ystride = 5000; }, [&] { ystride = 0; }), "rows of the result are not packed");
    CHECK(refused([&] { M = 9; }, [&] { M = 3; }), "more rows than waves");
    CHECK(refused([&] { stride = 65; }, [&] { stride = 40; }), "rank too large");
    int small = 1024;
    s1[7] = &small;
    CHECK(lora_part(layout(kS1 + "<256, 1, true>" + kS1p), s1).role == LoraRole::None, "the wide sum is for one row");
}

// ---------------------------------------------------------------- random lists
// Buffers are named by address. A kernel reads and writes whole buffers with known sizes, so the test can compare data flow exactly:
// for every read, which kernel wrote the bytes last.
constexpr uintptr_t kPage = 0x1000000;
struct Buf { uintptr_t lo; size_t n; };
struct Kernel {
    PlanItem p;
    TailInfo t;
    LoraPart l;
    std::vector<Buf> rd, wr;
    const float* partials = nullptr;
    int k_grid = 4, M = 4, N = 3072;
    bool wrong = false; // stage 2 that does not belong to the stage 1 in front of it
    void* args[18] = {};
};
static bool meet(const Buf& a, const Buf& b) { return a.lo < b.lo + b.n && b.lo < a.lo + a.n; }
static Region region_of(uintptr_t a) { return {a / kPage * kPage, a / kPage * kPage + kPage}; }

static void test_random() {
    std::mt19937 g(5);
    long pairs = 0, fused = 0, left = 0, moved = 0, refused_move = 0, saved = 0, beside = 0, tails = 0;
    for (int round = 0; round < 5000; ++round) {
        const int n = 8 + int(g() % 60), width = 1 + int(g() % 7);
        const size_t room = 0x20000 * (1 + g() % 8); // size of the scratch buffer as far as the planner knows
        const auto buf = [&](int page, int slot, size_t bytes) { return Buf{uintptr_t(page + 1) * kPage + uintptr_t(slot) * 0x40000, bytes}; };
        std::vector<Kernel> ks;
        const auto rd = [&](Kernel& k, Buf b) { k.rd.push_back(b); k.p.acc.push_back({region_of(b.lo), false, false, b.lo}); };
        const auto wr = [&](Kernel& k, Buf b) { k.wr.push_back(b); k.p.acc.push_back({region_of(b.lo), true, false, b.lo}); };
        // pages: 0 scratch, 1 result of stage 1, 2..5 results of projections, 6 inputs, 7 streams, 8 weights, 9 another scratch
        while (int(ks.size()) < n) {
            const int what = int(g() % 10);
            if (what < 6) { // projection, stage 1, stage 2, sometimes with something in between or slightly wrong
                const int M = 1 + int(g() % 8), N = (g() % 2) ? 3072 : 768, page = 2 + int(g() % 4);
                const bool relu2 = g() % 3 == 0;
                const Buf x = buf(6, int(g() % 3), size_t(M) * 3072 * 4), y = buf(page, int(g() % 2), size_t(M) * size_t(N) * 4), h = buf(1, int(g() % 2), 3 * 8 * 64 * 4);
                const Buf rot = buf(g() % 6 ? 0 : 9, 0, size_t(M) * size_t(N) * 2);
                Buf part = buf(0, g() % 2 ? 0 : 20, 4 * size_t(M) * size_t(N) * 4);
                Kernel p, a, b;
                p.M = M; p.N = N;
                p.p.threads = 100000;
                const int at = int(g() % 8); // the rotated input: often in another buffer, or somewhere in the scratch
                Buf in = at < 4 ? buf(6, 8, size_t(M) * 3072 * 2) : buf(0, at == 4 ? 1 : at == 5 ? 0 : 40, size_t(M) * 3072 * 2);
                if (meet(in, part)) in = buf(0, 40, in.n); // no kernel reads what it writes
                rd(p, in); rd(p, buf(8, int(g() % 3), 100));
                wr(p, part); wr(p, y);
                p.partials = reinterpret_cast<const float*>(part.lo);
                p.t.role = g() % 8 ? TailRole::Producer : TailRole::None;
                p.t.out = reinterpret_cast<const void*>(y.lo);
                p.t.rows = M;
                p.t.blocks = N / 128;
                a.l.role = LoraRole::Stage1;
                a.l.table[1] = &g;
                a.l.x = reinterpret_cast<const float*>(x.lo);
                a.l.h = reinterpret_cast<float*>(h.lo);
                a.l.slot = int(g() % 100);
                a.l.M = M; a.l.dim = 3072; a.l.stride = 40; a.l.h_arg = 5;
                a.p.threads = 5000;
                rd(a, x); wr(a, h);
                b.l = a.l;
                b.l.role = LoraRole::Stage2;
                b.l.x = nullptr;
                b.l.y = reinterpret_cast<float*>(y.lo);
                b.l.dim = N;
                b.p.threads = 5000;
                rd(b, h); rd(b, y); wr(b, y);
                if (relu2) {
                    b.l.kind = LoraTail::Relu2Wht;
                    b.l.w2_suh = reinterpret_cast<const void*>(buf(8, 5, 100).lo);
                    b.l.rotated = reinterpret_cast<void*>(rot.lo);
                    wr(b, rot);
                }
                const int odd = int(g() % 24);
                if (odd == 0) b.l.slot += 1;
                if (odd == 1) b.l.M += 1;
                if (odd == 7) b.l.phase = reinterpret_cast<const uint8_t*>(&g);
                if (odd == 8) b.l.table[0] = &g;
                b.wrong = odd == 0 || odd == 1 || odd == 7 || odd == 8;
                if (odd == 9) p.t.rows += 1;
                const auto other = [&] {
                    Kernel k;
                    const Buf c[] = {x, y, h, part, rot, buf(7, 0, 1000), buf(0, 30, 1000), in};
                    const int q = int(g() % 8);
                    if (g() % 2) rd(k, c[q]); else wr(k, c[q]);
                    rd(k, buf(6, 3, 1000)); wr(k, buf(7, 1 + int(g() % 3), 1000));
                    ks.push_back(k);
                };
                ks.push_back(p);
                if (odd == 2 || odd == 3) other();
                ks.push_back(a);
                if (odd == 4 || odd == 5) other();
                ks.push_back(b);
                if (odd == 6) other();
                ++pairs;
                if (N == 3072 && !relu2 && g() % 2) { // residual update
                    Kernel u;
                    rd(u, y); wr(u, buf(7, 0, size_t(M) * 3072 * 9)); wr(u, x);
                    u.t.role = TailRole::Update;
                    u.t.rows = M;
                    u.t.in[0] = p.t.out;
                    ks.push_back(u);
                }
                if (relu2) { Kernel w; rd(w, rot); wr(w, buf(2 + int(g() % 4), 2, 1000)); ks.push_back(w); }
            } else if (what == 6) { // leaves something in the scratch that is read much later
                Kernel k; wr(k, buf(0, g() % 2 ? 1 : 8 + int(g() % 40), 2000)); ks.push_back(k);
            } else if (what == 7) {
                Kernel k; rd(k, buf(0, g() % 2 ? 1 : 8 + int(g() % 40), 2000)); wr(k, buf(7, 2, 100)); ks.push_back(k);
            } else if (what == 8 && g() % 6 == 0) {
                Kernel k; k.p.known = false; if (g() % 4) { rd(k, buf(2, 0, 1000)); wr(k, buf(7, 4, 1000)); } ks.push_back(k);
            } else { // writes an input
                Kernel k; rd(k, buf(7, int(g() % 5), 1000)); wr(k, buf(6, int(g() % 3), 1000)); ks.push_back(k);
            }
        }
        for (Kernel& k : ks) {
            k.args[ProducerArgs::partials] = &k.partials; k.args[ProducerArgs::M] = &k.M;
            k.args[ProducerArgs::N] = &k.N; k.args[ProducerArgs::k_grid] = &k.k_grid;
        }
        std::vector<PlanItem> items; std::vector<TailInfo> info; std::vector<LoraPart> part;
        for (const Kernel& k : ks) { items.push_back(k.p); info.push_back(k.t); part.push_back(k.l); }
        const auto args = [&](int i) -> void* const* { return ks[size_t(i)].args; };
        const auto resolve = [&](const void* q, Region& r) {
            r = region_of(reinterpret_cast<uintptr_t>(q));
            r.hi = r.lo + room;
            return true;
        };
        const auto window = [&](int w) { const uintptr_t lo = uintptr_t(100 + w) * kPage; return Region{lo, lo + kLoraWindowFloats * 4}; };
        const std::vector<LoraFusion> f = find_lora(items, info, part, args, resolve);
        std::vector<int> origin, order_of;
        const std::vector<PlanItem> work = apply_lora(items, part, f, origin, window);
        // what the engine side does with the second fusion
        std::vector<int> s1_of(ks.size(), -1), s2_of(ks.size(), -1), is_s1(ks.size(), 0);
        for (const LoraFusion& x : f) if (x.projection >= 0) { s1_of[size_t(x.projection)] = x.stage1; s2_of[size_t(x.projection)] = x.stage2; is_s1[size_t(x.stage1)] = 1; }
        std::vector<TailInfo> winfo(work.size());
        for (size_t i = 0; i < work.size(); ++i) if (!is_s1[size_t(origin[i])]) winfo[i] = info[size_t(origin[i])];
        const std::vector<Fusion> ft = find_tails(work, winfo);
        const LevelPlan plan = plan_levels(apply_tails(work, winfo, ft, order_of), width);
        saved += plan_levels(items, width).levels - plan.levels;
        tails += long(ft.size());
        // new buffers
        std::vector<Kernel> now = ks;
        for (const LoraFusion& x : f) {
            const Buf old{reinterpret_cast<uintptr_t>(part[size_t(x.stage1)].h), 3 * 8 * 64 * 4}, nw{window(x.window).lo, 3 * 8 * 64 * 4};
            now[size_t(x.stage1)].wr[0] = nw;
            CHECK(ks[size_t(x.stage2)].rd[0].lo == old.lo, "stage 2 reads another buffer");
            CHECK(!ks[size_t(x.stage2)].wrong, "round %d: stage 2 %d belongs to another stage 1", round, x.stage2);
            CHECK(x.projection < 0 || ks[size_t(x.projection)].t.rows == part[size_t(x.stage2)].M, "round %d: projection %d has other rows", round, x.projection);
            now[size_t(x.stage2)].rd[0] = nw;
            if (x.projection < 0) { ++left; continue; }
            ++fused;
            if (x.partials) {
                ++moved;
                Buf& b = now[size_t(x.projection)].wr[0];
                b.lo = reinterpret_cast<uintptr_t>(x.partials);
                CHECK(region_of(b.lo).lo + room >= b.lo + b.n, "moved partial sums leave the buffer");
            }
        }
        for (size_t i = 0; i < ks.size(); ++i) { // a refused move: relu2 on partial sums that start where the output goes
            if (ks[i].t.role != TailRole::Producer || s1_of[i] >= 0) continue;
            for (size_t j = i + 1; j < std::min(ks.size(), i + 4); ++j)
                refused_move += (part[j].kind & LoraTail::Relu2Wht) && reinterpret_cast<uintptr_t>(ks[i].partials) == reinterpret_cast<uintptr_t>(part[j].rotated);
        }
        // Time of every original kernel: group * 4, tails later in the same group. Stage 2 = 1, update = 2.
        std::vector<int> when(ks.size(), -1), group(ks.size(), -1);
        int grp = 0;
        for (size_t k = 0; k < plan.order.size(); ++k) {
            grp += plan.barrier[k];
            const size_t w = size_t(order_of[size_t(plan.order[k])]), i = size_t(origin[w]);
            CHECK(group[i] < 0, "launched twice");
            group[i] = grp;
            if (s2_of[i] >= 0) { CHECK(group[size_t(s2_of[i])] < 0, "stage 2 launched"); group[size_t(s2_of[i])] = grp; }
        }
        std::vector<std::vector<int>> before(ks.size()); // counted predecessors
        for (size_t i = 0; i < ks.size(); ++i)
            if (s2_of[i] >= 0) {
                before[size_t(s2_of[i])] = {int(i), s1_of[i]};
                beside += group[size_t(s1_of[i])] == group[i];
                CHECK(group[size_t(s1_of[i])] <= group[i], "stage 1 behind the projection");
            }
        for (const Fusion& x : ft) {
            const size_t u = size_t(origin[size_t(x.update)]);
            CHECK(group[u] < 0, "a fused update is still launched");
            for (int q : {x.last, x.first}) {
                if (q < 0) continue;
                const size_t p = size_t(origin[size_t(q)]);
                before[u].push_back(int(p));
                if (s2_of[p] >= 0) { before[u].push_back(s2_of[p]); before[u].push_back(s1_of[p]); }
                group[u] = std::max(group[u], group[p]);
            }
        }
        for (size_t i = 0; i < ks.size(); ++i) CHECK(group[i] > 0, "round %d: kernel %zu never runs", round, i);
        const auto runs_before = [&](size_t i, size_t j) { // i is complete when j starts
            return group[i] < group[j] || std::count(before[j].begin(), before[j].end(), int(i)) != 0;
        };
        // Same data for every read: the last writer of the bytes is the same kernel, and nobody else writes them in between.
        for (size_t j = 0; j < ks.size(); ++j) {
            if (!items[j].known && items[j].acc.empty()) { // an unknown kernel may read everything
                for (size_t i = 0; i < ks.size(); ++i) if (i != j) CHECK(i < j ? group[i] < group[j] : group[j] < group[i], "round %d: unknown kernel %zu and %zu", round, j, i);
            }
            for (size_t b = 0; b < ks[j].rd.size(); ++b) {
                const Buf was = ks[j].rd[b], is = now[j].rd[b];
                int from = -1;
                for (size_t i = 0; i < j; ++i) for (const Buf& w : ks[i].wr) if (meet(w, was)) from = int(i);
                if (from >= 0) {
                    bool found = false;
                    for (const Buf& w : now[size_t(from)].wr) found = found || meet(w, is);
                    CHECK(found && runs_before(size_t(from), j), "round %d: %zu does not see the result of %d", round, j, from);
                }
                for (size_t i = 0; i < ks.size(); ++i) {
                    if (int(i) == from || i == j) continue;
                    for (const Buf& w : now[i].wr) {
                        if (!meet(w, is)) continue;
                        const bool early = from >= 0 ? runs_before(i, size_t(from)) : false, late = runs_before(j, i);
                        // before the first writer nobody may touch data that comes from outside
                        CHECK(early || late, "round %d: %zu overwrites what %zu reads (from %d)", round, i, j, from);
                    }
                }
            }
            for (size_t i = 0; i < j; ++i) // the last writer of a buffer stays the last one
                for (const Buf& a : ks[i].wr) for (const Buf& b : ks[j].wr)
                    if (meet(a, b) && a.lo / kPage != 2) CHECK(runs_before(i, j) || group[i] < group[j], "round %d: %zu and %zu write in another order", round, i, j);
        }
        // Stage 2 of a finished block runs while the projection works on others: not on the bytes the projection still needs.
        for (size_t p = 0; p < ks.size(); ++p) {
            if (s2_of[p] < 0) continue;
            const Kernel &P = now[p], &S = now[size_t(s2_of[p])];
            for (size_t w = 0; w < S.wr.size(); ++w) {
                for (const Buf& r : P.rd) CHECK(!meet(S.wr[w], r), "round %d: stage 2 writes the input of projection %zu", round, p);
                CHECK(!meet(S.wr[w], P.wr[0]), "round %d: stage 2 writes the partial sums of projection %zu", round, p);
                if (w > 0) CHECK(!meet(S.wr[w], P.wr[1]), "round %d: the rotated output lies on the result", round);
            }
            for (const Buf& r : P.rd) CHECK(!meet(P.wr[0], r), "round %d: partial sums on the input", round);
        }
    }
    std::printf("random lists: %ld targets, %ld fused (%ld beside their stage 1, %ld with moved partial sums), %ld only with a buffer of their own, "
                "%ld moves refused, %ld residual updates fused, %ld barriers saved\n", pairs, fused, beside, moved, left, refused_move, tails, saved);
    CHECK(fused > 10000 && moved > 500 && left > 1000 && refused_move > 500 && beside > 2000 && tails > 1000, "the test does not reach the interesting cases");
}

// The buffers for the results of stage 1 are used in turn. A target that is still open must not lose its buffer to a later one.
static void test_windows() {
    const auto at = [](int page, int k) { return uintptr_t(page + 1) * kPage + uintptr_t(k) * 0x40000; };
    std::vector<PlanItem> items; std::vector<TailInfo> info; std::vector<LoraPart> part;
    const auto add = [&](std::vector<Access> acc, TailInfo t, LoraPart l) { PlanItem p; p.acc = std::move(acc); items.push_back(p); info.push_back(t); part.push_back(l); return int(items.size()) - 1; };
    const auto rd = [](uintptr_t a, int page = -1) { const uintptr_t lo = page < 0 ? a : a / kPage * kPage; return Access{Region{lo, lo + 0x40000}, false, false, a}; };
    const auto wr = [&](uintptr_t a) { Access x = rd(a); x.write = true; return x; };
    LoraPart a, b;
    const auto pair = [&](int k) { // its own buffers, so that the targets are independent
        a = LoraPart{};
        a.role = LoraRole::Stage1; a.table[0] = &kNs; a.slot = k; a.M = 4; a.dim = 3072; a.stride = 40; a.h_arg = 5;
        a.x = reinterpret_cast<const float*>(at(6, 0)); a.h = reinterpret_cast<float*>(at(1, k));
        b = a;
        b.role = LoraRole::Stage2; b.x = nullptr; b.y = reinterpret_cast<float*>(at(2, k)); b.dim = 768;
    };
    const auto projection = [&](int k) { TailInfo t; t.role = TailRole::Producer; t.out = reinterpret_cast<const void*>(at(2, k)); t.rows = 4; t.blocks = 6; return add({rd(at(7, 0)), wr(at(2, k))}, t, {}); };
    const auto s1 = [&] { return add({rd(at(6, 0)), wr(reinterpret_cast<uintptr_t>(a.h))}, {}, a); };
    const auto s2 = [&] { return add({rd(reinterpret_cast<uintptr_t>(b.h)), rd(reinterpret_cast<uintptr_t>(b.y)), wr(reinterpret_cast<uintptr_t>(b.y))}, {}, b); };
    for (int open = 0; open < 2; ++open) { // 0: projection and stage 1 far in front of stage 2, 1: only the projection
        items.clear(); info.clear(); part.clear();
        pair(0);
        const LoraPart a0 = a, b0 = b;
        projection(0);
        const int first = open == 0 ? s1() : -1;
        for (int k = 1; k <= kLoraWindows + 4; ++k) { pair(k); projection(k); s1(); s2(); }
        a = a0; b = b0;
        if (open == 1) s1();
        const int last = s2();
        const auto none = [](int) -> void* const* { return nullptr; };
        const auto resolve = [](const void*, Region&) { return false; };
        const std::vector<LoraFusion> f = find_lora(items, info, part, none, resolve);
        std::map<int, std::vector<std::pair<int, int>>> use; // window -> first and last item that need it, in launch order
        for (const LoraFusion& x : f) use[x.window].push_back({x.projection >= 0 ? std::min(x.projection, x.stage1) : x.stage1, x.stage2});
        for (auto& [w, v] : use) {
            std::sort(v.begin(), v.end());
            for (size_t i = 1; i < v.size(); ++i) CHECK(v[i].first > v[i - 1].second, "window %d is given away at item %d, needed until %d", w, v[i].first, v[i - 1].second);
        }
        CHECK(int(f.size()) >= kLoraWindows + 4, "%zu targets", f.size());
        (void)first; (void)last;
    }
}

int main() {
    test_names();
    test_windows();
    test_args();
    test_random();
    std::printf("%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail != 0;
}
