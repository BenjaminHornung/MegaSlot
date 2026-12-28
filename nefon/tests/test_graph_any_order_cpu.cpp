// Native-Linux pack / A: CPU test of the barrier elision rule (include/graph_any_order.hpp).
//   1. signatures: const pointers read, plain pointers write, unknown structs are opaque
//   2. group rule against a brute-force oracle on random kernel sequences: no two kernels of a group
//      conflict, and a barrier is kept only where one is needed (or the group is full / unknown)
//   3. arena regions, including pointers into the middle of a sub-allocation
//   4. guard: every kernel that uses a mutable __device__ global, directly or through a helper, is in kGlobalUsers or kBankUsers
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
    test_collect_and_regions();
    test_global_guard(argc > 1 ? argv[1] : "");
    std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
