// Native-Linux pack / A: CPU test of the barrier elision rule (include/graph_any_order.hpp).
//   1. signatures: const pointers read, plain pointers write, unknown structs are opaque
//   2. group rule against a brute-force oracle on random kernel sequences: no two kernels of a group
//      conflict, and a barrier is kept only where one is needed (or the group is full / unknown)
//   3. arena regions, including pointers into the middle of a sub-allocation
//   4. level order against an oracle: conflicting kernels keep their order and are separated by a barrier, and no shorter
//      schedule exists (longest dependency chain)
//   5. guard: every kernel that uses a mutable __device__ global, directly or through a helper, is in kGlobalUsers or kBankUsers
// usage: test_graph_any_order_cpu [path to nefon/]
#include "graph_any_order.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <regex>
#include <set>
#include <sstream>

using namespace hf::any_order;
static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

struct Exl3Plan { const void* p[kGroupPlanReads]; };

static void test_signatures() {
    auto s = parse_signature("void hf::exl3_splitk_f32_lds_kernel<4, 8, true, false, true, true, false, false, 4>"
                             "(float const*, unsigned short const*, __half const*, __half const*, float*, float*, int, int, int, int const*)");
    CHECK(!s.opaque && s.args.size() == 10, "splitk: %zu args opaque=%d", s.args.size(), s.opaque);
    CHECK(s.args[0] == Arg::Read && s.args[4] == Arg::Write && s.args[6] == Arg::Value && s.args[9] == Arg::Read, "splitk kinds");
    s = parse_signature("void hf::exl3_multi_splitk_f32_lds_kernel<8, false, 4, true, true, 4>(float const*, hf::Exl3MultiKernelArgs, float*, int, int const*)");
    CHECK(!s.opaque && s.args[1] == Arg::Exl3Multi, "multi struct");
    s = parse_signature("void hf::nemochonk::(anonymous namespace)::gdp_decode_fused_h3_dk128_dv64_kernel<false, false, "
                        "(hf::nemochonk::(anonymous namespace)::H3Stage)1, false>(float const*, float*, int, hf::nemochonk::BatchGdpDeltaOut)");
    CHECK(!s.opaque && s.args.size() == 4 && s.args[3] == Arg::GdpDelta, "gdp delta, anonymous namespace in the name");
    CHECK(parse_signature("void f(ns::Unknown, float*)").opaque, "unknown struct must be opaque");
    CHECK(parse_signature("void f(float**)").opaque, "pointer to pointer must be opaque");
    CHECK(parse_signature("garbage").opaque, "no parameter list must be opaque");
    CHECK(parse_signature("void f()").args.empty() && !parse_signature("void f()").opaque, "no parameters");
    CHECK(parse_signature("void ns::draft_head_16k_stage1_kernel<1>(float*)").uses_globals, "global user");
    CHECK(!parse_signature("void ns::wide_res_read_kernel<1>(float*)").uses_globals, "not a global user");
    for (const char* k : {"exl3_splitk_f32_lds_kernel", "exl3_rmsnorm_splitk_f32_lds_kernel", "exl3_multi_splitk_f32_lds_kernel"}) {
        const Signature b = parse_signature("void hf::" + std::string(k) + "<4, true>(float const*, int, float*, int const*, int)");
        CHECK(b.bank_arg == 4 && !b.uses_globals && !b.opaque, "%s: bank argument", k);
        const Signature c = parse_signature("void hf::" + std::string(k) + "<4, true>(float const*, int, float*, int const*)");
        CHECK(c.bank_arg == -1 && c.uses_globals, "%s: an unexpected signature falls back to no overlap", k);
    }
    CHECK(parse_signature("void ns::other_kernel<1>(float*, int const*, int)").bank_arg == -1, "no bank argument");
    for (int p = 1; p < kMaxGroup; ++p) CHECK(bank_for(p) >= 2 && bank_for(p) < kCounterBanks && bank_for(p) != bank_for(p - 1), "bank_for");
    s = parse_signature("void hf::nemochonk::(anonymous namespace)::nemochonk_exl3_moe_w1_fused_grouped_kernel<2, 4, true, true, true, true>"
                        "(float const*, hf::nemochonk::(anonymous namespace)::Exl3GroupPlanView, hf::nemochonk::Exl3MoeExpertDev const*, "
                        "__half*, int, int, int, int, float, __half const*, bool)");
    CHECK(!s.opaque && s.args.size() == 11 && s.args[1] == Arg::GroupPlan && s.args[2] == Arg::Read && s.args[3] == Arg::Write,
          "expert group plan");
    s = parse_signature("void hf::nemochonk::(anonymous namespace)::fp8_linear_multi_m1_kernel<true>(hf::nemochonk::(anonymous namespace)::Fp8MultiM1Args, int const*)");
    CHECK(!s.opaque && s.args.size() == 2 && s.args[0] == Arg::Fp8Multi, "fused M=1 projections");
    s = parse_signature("void ns::lora_kernel<128>(ns::RuntimeLoRASlotDesc const*, ns::RuntimeLoRASlotDesc const* const*, float*)");
    CHECK(!s.opaque && s.args[0] == Arg::Read && s.args[1] == Arg::Read && s.args[2] == Arg::Write, "LoRA slot tables");
    CHECK(parse_signature("void f(ns::RuntimeLoRASlotDesc const**)").opaque, "a kernel that may write the pointer to the table");
    CHECK(parse_signature("void f(ns::Other const* const*)").opaque, "other pointers to pointers stay opaque");
    s = parse_signature("void hf::exl3_splitk_f32_lds_kernel<4, 8>(float const*, float*, int const*, int, hf::WideResTail, hf::LoraTail)");
    CHECK(s.bank_arg == 3 && !s.uses_globals && !s.opaque, "bank argument in front of two tails");
}

static void test_group_rule() {
    std::mt19937 rng(19);
    long joined = 0, total = 0;
    for (int trial = 0; trial < 4000; ++trial) {
        const int max_size = 1 + int(rng() % 6), regions = 3 + int(rng() % 12);
        Group g(max_size);
        std::vector<std::vector<Access>> group; // oracle copy of the open group
        for (int k = 0; k < 40; ++k) {
            std::vector<Access> a(1 + rng() % 4);
            for (Access& x : a) {
                const uintptr_t lo = 0x1000 + 0x100 * (rng() % regions);
                x = {Region{lo, lo + 0x100}, (rng() & 3) == 0};
            }
            const bool known = rng() % 20 != 0;
            bool conflict = false;
            for (auto& q : group)
                for (auto& y : q)
                    for (auto& x : a) conflict |= x.r.lo == y.r.lo && (x.write || y.write);
            const bool want = known && !group.empty() && int(group.size()) < max_size && !conflict;
            const bool got = g.admit(a, known);
            CHECK(got == want, "trial %d kernel %d: got %d want %d", trial, k, got, want);
            if (!got) group.clear();
            if (known) group.push_back(a);
            joined += got;
            ++total;
            if (rng() % 25 == 0) { g.close(); group.clear(); }
        }
    }
    std::printf("group rule: %ld of %ld random kernels joined a group\n", joined, total);
}

static bool clash(const std::vector<Access>& a, const std::vector<Access>& b) {
    for (const Access& x : a)
        for (const Access& y : b)
            if ((x.write || y.write) && x.r.lo < y.r.hi && y.r.lo < x.r.hi) return true;
    return false;
}

static void test_level_order() {
    std::mt19937 rng(41);
    long before = 0, after = 0, moved = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        const int n = 1 + int(rng() % 60), regions = 3 + int(rng() % 25);
        const int width = trial % 3 == 0 ? 1 + int(rng() % 4) : 1000;
        std::vector<PlanItem> it(static_cast<size_t>(n));
        for (PlanItem& p : it) {
            p.known = rng() % 30 != 0;
            p.threads = 32u << (rng() % 12);
            p.acc.resize(1 + rng() % 4);
            for (Access& x : p.acc) { // some regions overlap without being equal
                const uintptr_t lo = 0x1000 + 0x100 * (rng() % regions);
                x = {Region{lo, lo + (rng() % 9 == 0 ? 0x180 : 0x100)}, (rng() % 3) == 0};
            }
            if (!p.known) p.acc.clear();
        }
        const auto dep = [&](int a, int b) { return !it[size_t(a)].known || !it[size_t(b)].known || clash(it[size_t(a)].acc, it[size_t(b)].acc); };
        std::vector<int> chain(static_cast<size_t>(n), 1); // oracle: longest chain of dependent kernels
        int longest = 0;
        for (int b = 0; b < n; ++b) {
            for (int a = 0; a < b; ++a) if (dep(a, b)) chain[size_t(b)] = std::max(chain[size_t(b)], chain[size_t(a)] + 1);
            longest = std::max(longest, chain[size_t(b)]);
        }
        const LevelPlan p = plan_levels(it, width);
        std::vector<int> pos(static_cast<size_t>(n), -1), wave(static_cast<size_t>(n), 0);
        int w = 0, run = 0, barriers = 0;
        for (int k = 0; k < n; ++k) {
            const int i = p.order[size_t(k)];
            CHECK(i >= 0 && i < n && pos[size_t(i)] < 0, "trial %d: order is not a permutation", trial);
            pos[size_t(i)] = k;
            if (p.barrier[size_t(k)]) { ++w; ++barriers; run = 0; }
            CHECK(++run <= width, "trial %d: group wider than %d", trial, width);
            wave[size_t(i)] = w;
            moved += i != k;
        }
        CHECK(p.barrier[0] == 1 && barriers == p.levels, "trial %d: barrier count", trial);
        for (int a = 0; a < n; ++a)
            for (int b = a + 1; b < n; ++b)
                if (dep(a, b)) CHECK(wave[size_t(a)] < wave[size_t(b)], "trial %d: %d and %d depend on each other, waves %d %d", trial, a, b, wave[size_t(a)], wave[size_t(b)]);
        if (width >= n) CHECK(p.levels == longest, "trial %d: %d levels, longest chain %d", trial, p.levels, longest);
        before += n;
        after += p.levels;
    }
    std::printf("level order: %ld random kernels, %ld barriers left, %ld moved\n", before, after, moved);
    CHECK(plan_levels({}).order.empty(), "empty list");
}

static void test_collect_and_regions() {
    RegionTable t;
    static char arena[4096];
    t.add(arena, 1024);
    t.add(arena + 1024, 1024);
    Region r;
    CHECK(t.find(arena + 1023, r) && r.lo == reinterpret_cast<uintptr_t>(arena), "inner pointer");
    CHECK(t.find(arena + 1024, r) && r.lo == reinterpret_cast<uintptr_t>(arena + 1024), "next region");
    CHECK(!t.find(arena + 2048, r), "behind the arena");
    auto resolve = [&](const void* p, Region& out) { return t.find(p, out); };
    const Signature s = parse_signature("void f(float const*, float*, int)");
    const float* in = reinterpret_cast<float*>(arena + 8);
    float* out = reinterpret_cast<float*>(arena + 1032);
    float* outside = reinterpret_cast<float*>(arena + 3000);
    int n = 5;
    std::vector<Access> acc;
    void* ok_args[] = {&in, &out, &n};
    CHECK(collect_accesses(s, ok_args, resolve, acc) && acc.size() == 2 && !acc[0].write && acc[1].write, "accesses");
    void* bad_args[] = {&in, &outside, &n};
    CHECK(!collect_accesses(s, bad_args, resolve, acc), "unknown buffer must fail closed");
    struct { const void* rd[12]; void* wr[8]; int i[25]; int pad; const void* grd[2]; void* gwr[3]; } m{};
    static_assert(sizeof(m) == kExl3MultiGdnOff + 40);
    m.rd[3] = in; m.wr[1] = out; m.gwr[2] = arena;
    void* m_args[] = {&m};
    CHECK(collect_accesses(parse_signature("void f(hf::Exl3MultiKernelArgs)"), m_args, resolve, acc) && acc.size() == 3 &&
          acc[2].write, "struct pointers");
    Exl3Plan plan{{in, nullptr, in, in, nullptr, nullptr, in}};
    void* p_args[] = {&plan};
    CHECK(collect_accesses(parse_signature("void f(ns::Exl3GroupPlanView)"), p_args, resolve, acc) && acc.size() == 4 && !acc[3].write,
          "group plan pointers");
    struct Proj { const void *w, *scales, *x; void* y; int n[4]; };
    struct { Proj p[kFp8MultiMax]; int count; float clamp; } f{};
    static_assert(sizeof(Proj) == kFp8MultiProj && offsetof(Proj, y) == 8 * kFp8MultiReads);
    f.p[0] = {in, in, in, out, {}};
    f.p[1] = {in, nullptr, in, out + 8, {}};
    f.p[2] = {outside, outside, outside, outside, {}}; // behind `count`
    f.count = 2;
    void* f_args[] = {&f};
    const Signature fs = parse_signature("void f(ns::Fp8MultiM1Args)");
    CHECK(collect_accesses(fs, f_args, resolve, acc) && acc.size() == 7 && acc[3].write && acc[6].write && !acc[5].write &&
          acc[6].at == reinterpret_cast<uintptr_t>(out + 8), "fused M=1 projections");
    f.count = 3;
    CHECK(!collect_accesses(fs, f_args, resolve, acc), "one buffer of the third projection is unknown");
    f.count = 9;
    CHECK(!collect_accesses(fs, f_args, resolve, acc), "impossible number of projections");
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(arena);
    CHECK(t.split(arena + 512) && t.find(arena + 511, r) && r.lo == a0 && r.hi == a0 + 512, "split, lower part");
    CHECK(t.find(arena + 512, r) && r.lo == a0 + 512 && r.hi == a0 + 1024 && t.find(arena + 1024, r) && r.lo == a0 + 1024, "split, upper part");
    CHECK(!t.split(arena + 512) && !t.split(arena + 3000), "split at a border or outside changes nothing");
    t.drop(arena, 2048);
    CHECK(!t.find(arena, r), "dropped");
}

static bool has_word(const std::string& line, const std::string& w) {
    const auto id = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    for (size_t p = line.find(w); p != std::string::npos; p = line.find(w, p + 1))
        if ((p == 0 || !id(line[p - 1])) && (p + w.size() >= line.size() || !id(line[p + w.size()]))) return true;
    return false;
}

// Collects the mutable __device__ globals of all sources, then the __device__ helpers that use them (and helpers of helpers).
// Every kernel that ends up using one must be known to the analysis.
static void test_global_guard(const std::string& root) {
    namespace fs = std::filesystem;
    if (root.empty() || !fs::exists(root + "/csrc")) { std::printf("global guard skipped (no source path)\n"); return; }
    const std::regex decl(R"(^(?:static\s+|inline\s+)*__device__\s+(?!__constant__|__forceinline__|inline\b|const\b|constexpr\b|static\s+const\b)[\w:<> ]+\s\b(\w+)\s*(\[|=|;))");
    const std::regex fn(R"(^(?:template\s*<.*>\s*)?(?:__global__\s+)?(?:__launch_bounds__\([^)]*\)\s*)?(?:void|inline|static|bool|int|__device__|__forceinline__|float).*?\b(\w+)\s*\()");
    const std::regex own_line(R"(^(\w+_kernel)\s*\()"); // "__global__ void __launch_bounds__(..)" stands on the line above
    std::set<std::string> globals, words;
    std::vector<std::pair<std::string, std::pair<bool, std::string>>> body; // function -> (is a __device__ helper, line)
    for (const char* dir : {"/csrc", "/include"}) {
        for (const auto& e : fs::recursive_directory_iterator(root + dir)) {
            const auto ext = e.path().extension();
            if (ext != ".cu" && ext != ".cuh") continue;
            std::ifstream f(e.path());
            std::string cur;
            bool helper = false;
            std::smatch m;
            for (std::string l; std::getline(f, l);) {
                if (const size_t c = l.find("//"); c != std::string::npos) l.resize(c);
                if (l.empty()) continue;
                if (std::regex_search(l, m, decl)) { globals.insert(m[1]); continue; }
                if (l[0] != ' ' && l[0] != '}' && l[0] != '#' &&
                    ((std::regex_search(l, m, fn) && m[1] != "__launch_bounds__") || std::regex_search(l, m, own_line))) {
                    cur = m[1];
                    helper = l.find("__device__") != std::string::npos;
                }
                if (l.find("HIP_SYMBOL") == std::string::npos && !cur.empty()) body.push_back({cur, {helper, l}});
            }
        }
    }
    words = globals;
    for (size_t before = 0; before != words.size();) { // helpers that lead to a global
        before = words.size();
        for (const auto& [f, b] : body)
            if (b.first && !words.count(f))
                for (const auto& w : words) if (w != f && has_word(b.second, w)) { words.insert(f); break; }
    }
    std::set<std::string> kernels;
    for (const auto& [f, b] : body) {
        if (b.first || f.find("_kernel") == std::string::npos || kernels.count(f)) continue;
        for (const auto& w : words) if (has_word(b.second, w)) { kernels.insert(f); break; }
    }
    for (const auto& k : kernels) {
        const Signature s = parse_signature("void " + k + "<1>(float*, int const*, int)");
        CHECK(s.uses_globals || s.bank_arg >= 0, "%s uses a mutable __device__ global but the analysis does not know it", k.c_str());
    }
    CHECK(globals.count("g_exl3_splitk_done") == 1 && words.count("exl3_splitk_arrive_last") == 1 && globals.size() >= 9 && kernels.size() >= 20,
          "guard found too little (globals=%zu helpers=%zu kernels=%zu), pattern outdated?", globals.size(), words.size() - globals.size(), kernels.size());
    std::printf("global guard: %zu mutable __device__ globals, %zu helpers, %zu kernels, all covered\n", globals.size(), words.size() - globals.size(), kernels.size());
    if (std::getenv("VERBOSE")) {
        for (const auto& g : globals) std::printf("  global %s\n", g.c_str());
        for (const auto& k : kernels) std::printf("  kernel %s\n", k.c_str());
    }
}

int main(int argc, char** argv) {
    test_signatures();
    test_group_rule();
    test_level_order();
    test_collect_and_regions();
    test_global_guard(argc > 1 ? argv[1] : "");
    std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
