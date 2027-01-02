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
#include "graph_tail_fusion.hpp"
#include "lora_tail.hpp"
#include "nemochonk_lastkv_device.cuh"
#include "nemochonk_tool_tombstone.hpp"
#include "nemochonk_w125_b_specdepth_kvstash.hpp"

#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <type_traits>

// Wave-141-B: compile-time ABI guards for structs classified in graph_any_order.hpp.
static_assert(std::is_trivially_copyable_v<hf::nemochonk::w125b::B4PktLayout>);
static_assert(std::is_trivially_copyable_v<hf::nemochonk::w125b::B4HardRows>);
static_assert(std::is_trivially_copyable_v<hf::nemochonk::tool_tombstone::ToolTombstoneTable>);
static_assert(std::is_trivially_copyable_v<hf::nemochonk::lastkv::FarLseBias>);
static_assert(std::is_trivially_copyable_v<hf::nemochonk::lastkv::MergeArgs>);
static_assert(sizeof(hf::nemochonk::lastkv::MergeArgs) == 48 &&
              offsetof(hf::nemochonk::lastkv::MergeArgs, o_local) == 0 &&
              offsetof(hf::nemochonk::lastkv::MergeArgs, lse_local) == 8 &&
              offsetof(hf::nemochonk::lastkv::MergeArgs, o_donor) == 16 &&
              offsetof(hf::nemochonk::lastkv::MergeArgs, lse_donor) == 24 &&
              offsetof(hf::nemochonk::lastkv::MergeArgs, o_out) == hf::any_order::kLastKvMergeWritesOff &&
              offsetof(hf::nemochonk::lastkv::MergeArgs, lse_out) == hf::any_order::kLastKvMergeWritesOff + 8);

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

static bool is_ident_char(char c) noexcept {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

static void skip_spaces(const std::string& s, size_t& i) noexcept {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r')) ++i;
}

static bool match_kw(const std::string& s, size_t pos, std::string_view kw) noexcept {
    if (pos + kw.size() > s.size() || s.compare(pos, kw.size(), kw.data(), kw.size()) != 0) return false;
    return pos + kw.size() == s.size() || !is_ident_char(s[pos + kw.size()]);
}

// Pure-C++ mirror of the mutable __device__ global declaration matcher (avoids GCC-15 <regex> -Werror warnings).
static bool parse_device_global_decl(const std::string& l, std::string& name_out) {
    size_t i = 0;
    while (true) {
        if (match_kw(l, i, "static")) { i += 6; skip_spaces(l, i); }
        else if (match_kw(l, i, "inline")) { i += 6; skip_spaces(l, i); }
        else break;
    }
    if (!match_kw(l, i, "__device__")) return false;
    i += 10;
    if (i >= l.size() || !(l[i] == ' ' || l[i] == '\t')) return false;
    skip_spaces(l, i);
    if (match_kw(l, i, "__constant__") || match_kw(l, i, "__forceinline__") ||
        match_kw(l, i, "inline") || match_kw(l, i, "const") || match_kw(l, i, "constexpr")) return false;
    if (match_kw(l, i, "static")) {
        size_t j = i + 6;
        skip_spaces(l, j);
        if (match_kw(l, j, "const")) return false;
    }
    // Scan type + whitespace + identifier followed by '[', '=', or ';' (rejecting '(').
    size_t term = std::string::npos;
    for (size_t k = i; k < l.size(); ++k) {
        const char c = l[k];
        if (c == '[' || c == '=' || c == ';') { term = k; break; }
        if (!(is_ident_char(c) || c == ':' || c == '<' || c == '>' || c == ' ' || c == '\t')) return false;
    }
    if (term == std::string::npos) return false;
    size_t end = term;
    while (end > i && (l[end - 1] == ' ' || l[end - 1] == '\t')) --end;
    size_t beg = end;
    while (beg > i && is_ident_char(l[beg - 1])) --beg;
    if (beg == end || beg == i) return false;
    if (!(l[beg - 1] == ' ' || l[beg - 1] == '\t')) return false;
    name_out = l.substr(beg, end - beg);
    return true;
}

// Pure-C++ mirror of the function / kernel header matcher for test_global_guard().
static bool parse_fn_header(const std::string& l, std::string& name_out) {
    if (l.empty() || l[0] == ' ' || l[0] == '\t' || l[0] == '}' || l[0] == '#') return false;
    // Own-line kernel name: "^(\w+_kernel)\s*\("
    {
        size_t k = 0;
        while (k < l.size() && is_ident_char(l[k])) ++k;
        if (k > 7 && l.compare(k - 7, 7, "_kernel") == 0) {
            size_t j = k;
            skip_spaces(l, j);
            if (j < l.size() && l[j] == '(') {
                name_out = l.substr(0, k);
                return true;
            }
        }
    }
    size_t i = 0;
    if (match_kw(l, i, "template")) {
        i += 8;
        skip_spaces(l, i);
        if (i >= l.size() || l[i] != '<') return false;
        const size_t gt = l.rfind('>');
        if (gt == std::string::npos || gt <= i) return false;
        i = gt + 1;
        skip_spaces(l, i);
    }
    if (match_kw(l, i, "__global__")) { i += 10; skip_spaces(l, i); }
    if (match_kw(l, i, "__launch_bounds__")) {
        const size_t rp = l.find(')', i + 17);
        if (rp == std::string::npos) return false;
        i = rp + 1;
        skip_spaces(l, i);
    }
    static constexpr std::string_view kLeads[] = {
        "void", "inline", "static", "bool", "int", "__device__", "__forceinline__", "float"};
    bool lead_ok = false;
    for (std::string_view kw : kLeads) {
        if (match_kw(l, i, kw)) { lead_ok = true; i += kw.size(); break; }
    }
    if (!lead_ok) return false;
    // Find first identifier immediately before '(' (skipping __launch_bounds__).
    for (size_t pos = i; pos < l.size(); ++pos) {
        if (l[pos] != '(') continue;
        size_t end = pos;
        while (end > i && (l[end - 1] == ' ' || l[end - 1] == '\t')) --end;
        size_t beg = end;
        while (beg > i && is_ident_char(l[beg - 1])) --beg;
        if (beg < end) {
            const std::string cand = l.substr(beg, end - beg);
            if (cand != "__launch_bounds__") {
                name_out = cand;
                return true;
            }
        }
    }
    return false;
}

// Collects the mutable __device__ globals of all sources, then the __device__ helpers that use them (and helpers of helpers).
// Every kernel that ends up using one must be known to the analysis.
static void test_global_guard(const std::string& root) {
    namespace fs = std::filesystem;
    if (root.empty() || !fs::exists(root + "/csrc")) { std::printf("global guard skipped (no source path)\n"); return; }
    std::set<std::string> globals, words;
    std::vector<std::pair<std::string, std::pair<bool, std::string>>> body; // function -> (is a __device__ helper, line)
    for (const char* dir : {"/csrc", "/include"}) {
        for (const auto& e : fs::recursive_directory_iterator(root + dir)) {
            const auto ext = e.path().extension();
            if (ext != ".cu" && ext != ".cuh") continue;
            std::ifstream f(e.path());
            std::string cur;
            bool helper = false;
            for (std::string l; std::getline(f, l);) {
                if (const size_t c = l.find("//"); c != std::string::npos) l.resize(c);
                if (l.empty()) continue;
                std::string sym;
                if (parse_device_global_decl(l, sym)) { globals.insert(sym); continue; }
                if (parse_fn_header(l, sym)) {
                    cur = sym;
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

static void test_wave136_140_kernels() {
    // 64 MiB synthetic arena mimicking d_scratch_bf16_ (40 MiB) + d_moe_branch_scratch_ (16 MiB) +
    // named IO regions so collect_accesses() and plan_levels() run end-to-end with real byte ranges.
    static std::vector<char> backing(64ULL << 20);
    char* const base = backing.data();
    char* const scratch = base;                       // [0, 40 MiB): d_scratch_bf16_
    char* const moe_sc  = base + (40ULL << 20);       // [40, 56 MiB): d_moe_branch_scratch_
    char* const io0     = base + (56ULL << 20);       // [56, 57 MiB)
    char* const io1     = base + (57ULL << 20);       // [57, 58 MiB)
    char* const io2     = base + (58ULL << 20);       // [58, 59 MiB)
    char* const io3     = base + (59ULL << 20);       // [59, 60 MiB)
    char* const io4     = base + (60ULL << 20);       // [60, 61 MiB)
    char* const io5     = base + (61ULL << 20);       // [61, 62 MiB)
    char* const io6     = base + (62ULL << 20);       // [62, 63 MiB)
    char* const outside = base + (63ULL << 20) + 64;  // unregistered -> fail closed

    RegionTable rt;
    rt.add(scratch, 40ULL << 20);
    rt.add(moe_sc,  16ULL << 20);
    rt.add(io0, 1ULL << 20);
    rt.add(io1, 1ULL << 20);
    rt.add(io2, 1ULL << 20);
    rt.add(io3, 1ULL << 20);
    rt.add(io4, 1ULL << 20);
    rt.add(io5, 1ULL << 20);
    rt.add(io6, 1ULL << 20);
    auto resolve = [&](const void* p, Region& r) { return rt.find(p, r); };

    // -----------------------------------------------------------------------
    // 1. W137-C / W139-A / W140-D ordered EXL3 single-out kernels (CAP_MODE = -12)
    // -----------------------------------------------------------------------
    const std::string kExl3Params =
        "(float const*, __half const*, unsigned short const*, __half const*, __half const*, "
        "float*, float*, __half*, __half const*, float, int, int, int, int, int const*, int, "
        "hf::WideResTail, hf::LoraTail)";
    for (int bits : {2, 3, 4, 5, 6, 8}) {
        for (const char* nt : {"false", "true"}) {
            const std::string dem_off =
                "void hf::exl3_splitk_f32_lds_kernel<" + std::to_string(bits) +
                ", 8, true, false, " + nt + ", true, false, false, -12, false, false, false, false, false, false>" + kExl3Params;
            const Signature s = parse_signature(dem_off);
            CHECK(!s.opaque && !s.uses_globals && s.bank_arg == 15 && s.args.size() == 18,
                  "W137-C/W140-D B=%d NT=%s signature failed: opq=%d glob=%d bank=%d nargs=%zu",
                  bits, nt, s.opaque, s.uses_globals, s.bank_arg, s.args.size());
            // Exact RW parity against moe_trellis_verify_internal.cuh:2119
            CHECK(s.args[0] == Arg::Read && s.args[1] == Arg::Read && s.args[2] == Arg::Read &&
                  s.args[3] == Arg::Read && s.args[4] == Arg::Read &&
                  s.args[5] == Arg::Write && s.args[6] == Arg::Write && s.args[7] == Arg::Write &&
                  s.args[8] == Arg::Read && s.args[9] == Arg::Value &&
                  s.args[10] == Arg::Value && s.args[11] == Arg::Value && s.args[12] == Arg::Value &&
                  s.args[13] == Arg::Value && s.args[14] == Arg::Read && s.args[15] == Arg::Value &&
                  s.args[16] == Arg::Tail && s.args[17] == Arg::Tail,
                  "W137-C/W140-D B=%d exact arg-kind parity", bits);
            // Wave-140 f75ee64 compiles HAS_TAIL=false, HAS_LORA=false -> MUST fail closed in tail_fusion!
            const ProducerCaps pc_off = tail_producer_caps(dem_off, s);
            CHECK(!pc_off.has_tail && !pc_off.has_lora && tail_match_ex(dem_off, s, true, true).role == TailRole::None,
                  "W140-D B=%d HAS_TAIL=false must NOT fuse WideResTail", bits);

            // Future W141-A HAS_TAIL=true on ordered -12 (grid.z == 1) -> recognized as TailRole::Producer!
            const std::string dem_on =
                "void hf::exl3_splitk_f32_lds_kernel<" + std::to_string(bits) +
                ", 8, true, false, " + nt + ", true, false, false, -12, true, false, false, false, false, false>" + kExl3Params;
            const Signature s_on = parse_signature(dem_on);
            const ProducerCaps pc_on = tail_producer_caps(dem_on, s_on);
            CHECK(!s_on.opaque && s_on.bank_arg == 15 && pc_on.has_tail && !pc_on.has_lora &&
                  tail_match_ex(dem_on, s_on, false, false).role == TailRole::Producer,
                  "Ordered -12 HAS_TAIL=true must classify as TailRole::Producer");
        }
    }
    // Multi-row-group grid.z > 1 safety guard (e.g. mtp_linear 3072x6144 row_groups=2).
    CHECK(tail_producer_grid_safe(0u) && tail_producer_grid_safe(1u) &&
          !tail_producer_grid_safe(2u) && !tail_producer_grid_safe(4u),
          "tail_producer_grid_safe must reject grid.z > 1");

    // End-to-end M=12 collect_accesses + partials narrowing + bank assignment + RW hazard + tail fusion
    {
        const std::string dem_rd =
            "void hf::exl3_splitk_f32_lds_kernel<8, 8, true, false, true, true, false, false, -12, false, false, false, false, false, false>" + kExl3Params;
        const std::string dem_wo =
            "void hf::exl3_splitk_f32_lds_kernel<4, 8, true, false, false, true, false, false, -12, true, false, false, false, false, false>" + kExl3Params;
        const Signature sig_rd = parse_signature(dem_rd);
        const Signature sig_wo = parse_signature(dem_wo);

        const void *x_rd = io0, *x_wo = io1, *nullp = nullptr, *tr = io2, *suh = io2, *svh = io2;
        void *part_rd = scratch + trunk_scratch_slot_offset(TrunkScratchSlot::DsaKv); // +8 MiB
        void *part_wo = scratch + trunk_scratch_slot_offset(TrunkScratchSlot::Primary); // +0 MiB
        void *y_rd = io3, *y_wo = io4;
        float clamp = 0.0f;
        int M = 12, K_rd = 3072, N_rd = 768, kg_rd = 16, bank0 = 0;
        int K_wo = 1536, N_wo = 3072, kg_wo = 8;
        hf::WideResTail empty_tail{};
        hf::LoraTail empty_lora{};
        void* args_rd[18] = {&x_rd, &nullp, &tr, &suh, &svh, &part_rd, &y_rd, &nullp, &nullp,
                             &clamp, &M, &K_rd, &N_rd, &kg_rd, &nullp, &bank0, &empty_tail, &empty_lora};
        void* args_wo[18] = {&x_wo, &nullp, &tr, &suh, &svh, &part_wo, &y_wo, &nullp, &nullp,
                             &clamp, &M, &K_wo, &N_wo, &kg_wo, &nullp, &bank0, &empty_tail, &empty_lora};

        std::vector<Access> acc_rd, acc_wo;
        CHECK(collect_accesses(sig_rd, args_rd, resolve, acc_rd, true, dem_rd, false, true, 16),
              "W140-D routed_down M=12 collect_accesses must succeed");
        CHECK(collect_accesses(sig_wo, args_wo, resolve, acc_wo, true, dem_wo, false, true, 16),
              "W137-C gdp_wo M=12 collect_accesses must succeed");
        // Verify partials narrowed to exact byte counts inside d_scratch_bf16_
        auto find_at = [](const std::vector<Access>& a, const void* ptr) -> const Access* {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
            for (const Access& x : a) if (x.at == addr) return &x;
            return nullptr;
        };
        const Access* a_part_rd = find_at(acc_rd, part_rd);
        const Access* a_part_wo = find_at(acc_wo, part_wo);
        CHECK(a_part_rd && a_part_rd->write &&
              (a_part_rd->r.hi - a_part_rd->r.lo) == size_t(kg_rd) * size_t(M) * size_t(N_rd) * sizeof(float),
              "W140-D routed_down M=12 partials narrowed to 589824 B");
        CHECK(a_part_wo && a_part_wo->write &&
              (a_part_wo->r.hi - a_part_wo->r.lo) == size_t(kg_wo) * size_t(M) * size_t(N_wo) * sizeof(float),
              "W137-C gdp_wo M=12 partials narrowed to 1179648 B");

        // Independent ordered EXL3 launches on disjoint scratch slots overlap (1 barrier) + get distinct banks!
        const LevelPlan lp_par = plan_levels({PlanItem{acc_rd, true, 1024}, PlanItem{acc_wo, true, 1024}}, 4);
        CHECK(lp_par.levels == 1, "disjoint ordered EXL3 M=12 kernels must share 1 level, got %d", lp_par.levels);
        uint32_t bmask = 0u;
        const int b1 = assign_wave_bank(bmask, 0);
        const int b2 = assign_wave_bank(bmask, 0);
        CHECK(b1 == 0 && b2 == 1 && b1 != b2, "concurrent ordered EXL3 kernels must claim distinct counter banks");

        // Overlapping partials -> MUST serialize (2 barriers, NO false barrier elision)!
        void* overlap_part = part_wo;
        args_rd[5] = &overlap_part;
        std::vector<Access> acc_rd_clash;
        CHECK(collect_accesses(sig_rd, args_rd, resolve, acc_rd_clash, true, dem_rd, false, true, 16), "clash collect");
        const LevelPlan lp_clash = plan_levels({PlanItem{acc_rd_clash, true, 1024}, PlanItem{acc_wo, true, 1024}}, 4);
        CHECK(lp_clash.levels == 2, "overlapping partials must keep barrier, got %d", lp_clash.levels);
        args_rd[5] = &part_rd;

        // End-to-end Patch-J tail fusion for ordered -12 HAS_TAIL=true producer + wide_res_write_and_dual_read_w94
        const std::string dem_upd =
            "hf::nemochonk::(anonymous namespace)::wide_res_write_and_dual_read_h3072_r3_fp24_w94_kernel"
            "(unsigned short*, unsigned char*, float const*, float const*, float const*, float const*, float, "
            "float const*, float const*, float*, float const*, float const*, float*, int, int, int, float, int const*)";
        const Signature sig_upd = parse_signature(dem_upd);
        const TailMatch tm_upd = tail_match_ex(dem_upd, sig_upd, false, false);
        CHECK(!sig_upd.opaque && tm_upd.role == TailRole::Update, "w94 update recognized");
        void *hi = io5, *lo = io5 + 4096, *out1 = io6, *out2 = nullptr;
        const void *wl = io2, *retl = io2, *r1 = io2, *nw1 = io2, *r2 = nullptr, *nw2 = nullptr, *es = io2 + 256;
        float mf = 0.1f, eps = 1e-5f;
        int H = 3072, R = 3;
        args_wo[14] = &es; // V4 matching d_early_stop
        void* args_upd[18] = {&hi, &lo, &y_wo, &nullp, &wl, &retl, &mf, &r1, &nw1, &out1,
                              &r2, &nw2, &out2, &M, &H, &R, &eps, &es};
        std::vector<Access> acc_wo_es, acc_upd;
        CHECK(collect_accesses(sig_wo, args_wo, resolve, acc_wo_es, true, dem_wo, false, true, 16) &&
              collect_accesses(sig_upd, args_upd, resolve, acc_upd),
              "tail fusion collect");
        TailInfo ti_wo = tail_info(TailRole::Producer, args_wo);
        ti_wo.has_tail = tail_producer_caps(dem_wo, sig_wo).has_tail && tail_producer_grid_safe(1u);
        ti_wo.has_lora = false;
        const TailInfo ti_upd = tail_info(TailRole::Update, args_upd);
        const auto fusions = find_tails({PlanItem{acc_wo_es, true, 1024}, PlanItem{acc_upd, true, 512}}, {ti_wo, ti_upd});
        CHECK(fusions.size() == 1 && fusions[0].last == 0 && fusions[0].update == 1 && fusions[0].total == 24,
              "ordered -12 HAS_TAIL=true + grid.z==1 + matching d_early_stop must fuse residual update");
        // Verify grid.z == 2 blocks fusion (fail-closed)
        TailInfo ti_wo_z2 = ti_wo;
        ti_wo_z2.has_tail = tail_producer_caps(dem_wo, sig_wo).has_tail && tail_producer_grid_safe(2u);
        CHECK(find_tails({PlanItem{acc_wo_es, true, 1024}, PlanItem{acc_upd, true, 512}}, {ti_wo_z2, ti_upd}).empty(),
              "ordered -12 with grid.z==2 MUST fail closed in find_tails");
    }

    // -----------------------------------------------------------------------
    // 2. W140-A DSA MQA fused last-CTA split-reduce (kGlobalUsers protection!)
    // -----------------------------------------------------------------------
    {
        const std::string dem_mqa =
            "hf::nemochonk::dsa_sparse_mqa_k4v2_eden_d256_lastcta_fused_kernel"
            "(float const*, unsigned char const*, int const*, int const*, float*, float*, float*, float*, "
            "int, int, int, int, float, int, unsigned int, int const*, int const*, float const*, "
            "int const*, int const*, int const*, int)";
        const Signature s = parse_signature(dem_mqa);
        CHECK(!s.opaque && s.uses_globals && s.bank_arg == -1 && s.args.size() == 22,
              "W140-A MQA signature: opq=%d glob=%d bank=%d nargs=%zu", s.opaque, s.uses_globals, s.bank_arg, s.args.size());
        CHECK(s.args[0] == Arg::Read && s.args[1] == Arg::Read && s.args[2] == Arg::Read && s.args[3] == Arg::Read &&
              s.args[4] == Arg::Write && s.args[5] == Arg::Write && s.args[6] == Arg::Write && s.args[7] == Arg::Write &&
              s.args[15] == Arg::Read && s.args[16] == Arg::Read && s.args[17] == Arg::Read &&
              s.args[18] == Arg::Read && s.args[19] == Arg::Read && s.args[20] == Arg::Read && s.args[21] == Arg::Value,
              "W140-A MQA exact RW indices");
        CHECK(is_known_mtp_kernel(dem_mqa), "W140-A MQA registered in kMtpKnownKernels");
        CHECK(classify_queue_affinity(dem_mqa, {}, {}) == QueueAffinity::Main, "W140-A MQA stays Main");

        // Two W140-A MQA kernels on DISJOINT buffers MUST still serialize because of g_w140a_mqa_arr!
        const void *r0 = io0, *r1 = io1, *np = nullptr;
        void *w0 = io2, *w1 = io3;
        int iv = 12; float fv = 1.0f; unsigned int uv = 0u;
        void* a0[22] = {&r0, &r0, &r0, &r0, &w0, &w0, &w0, &w0, &iv, &iv, &iv, &iv, &fv, &iv, &uv,
                        &np, &np, &np, &np, &np, &np, &iv};
        void* a1[22] = {&r1, &r1, &r1, &r1, &w1, &w1, &w1, &w1, &iv, &iv, &iv, &iv, &fv, &iv, &uv,
                        &np, &np, &np, &np, &np, &np, &iv};
        std::vector<Access> acc0, acc1;
        CHECK(collect_accesses(s, a0, resolve, acc0) && collect_accesses(s, a1, resolve, acc1), "W140-A collect");
        CHECK(plan_levels({PlanItem{acc0, true, 1024}, PlanItem{acc1, true, 1024}}, 4).levels == 2,
              "two W140-A MQA kernels MUST serialize via kGlobalUsers pseudo-region");
    }

    // -----------------------------------------------------------------------
    // 3. W140-B W100 fused cold-W2 (explicit done_counters Write hazard + RoutedMoE affinity)
    // -----------------------------------------------------------------------
    {
        const std::string dem_w140b =
            "void hf::nemochonk::w100_moe::(anonymous namespace)::w140b_cold_w2_fused_fast_warm_kernel<15, true, true>"
            "(__half const*, hf::nemochonk::w100_moe::W100TwoBucketPlanDev const*, hf::nemochonk::Exl3MoeExpertDev const*, "
            "float*, int, int, int, int, int, int const*, float const*, float*, unsigned int*, int, int, bool, int, int)";
        const Signature s = parse_signature(dem_w140b);
        CHECK(!s.opaque && !s.uses_globals && s.bank_arg == -1 && s.args.size() == 18,
              "W140-B signature: opq=%d glob=%d nargs=%zu", s.opaque, s.uses_globals, s.args.size());
        CHECK(s.args[0] == Arg::Read && s.args[1] == Arg::Read && s.args[2] == Arg::Read &&
              s.args[3] == Arg::Write && s.args[9] == Arg::Read && s.args[10] == Arg::Read &&
              s.args[11] == Arg::Write && s.args[12] == Arg::Write && s.args[15] == Arg::Value,
              "W140-B exact RW indices (partials@3, y_out@11, done_counters@12 = Write)");
        CHECK(classify_queue_affinity(dem_w140b, {}, {}) == QueueAffinity::RoutedMoE,
              "W140-B must classify as RoutedMoE via w140b_ token");

        const void *a1r = io0, *pln = io0, *exp = io0, *tk = io0, *tw = io0;
        void *part0 = io1, *part1 = io2, *y0 = io3, *y1 = io4, *done = io5;
        int iv = 12; bool bv = false;
        void* k0[18] = {&a1r, &pln, &exp, &part0, &iv, &iv, &iv, &iv, &iv, &tk, &tw, &y0, &done, &iv, &iv, &bv, &iv, &iv};
        void* k1[18] = {&a1r, &pln, &exp, &part1, &iv, &iv, &iv, &iv, &iv, &tk, &tw, &y1, &done, &iv, &iv, &bv, &iv, &iv};
        std::vector<Access> acc0, acc1;
        CHECK(collect_accesses(s, k0, resolve, acc0) && collect_accesses(s, k1, resolve, acc1), "W140-B collect");
        CHECK(plan_levels({PlanItem{acc0, true, 1024}, PlanItem{acc1, true, 1024}}, 4).levels == 2,
              "two W140-B kernels sharing d_done_counters MUST serialize");
    }

    // -----------------------------------------------------------------------
    // 4. W136-A / W136-C GDP-32L kernels
    // -----------------------------------------------------------------------
    {
        const std::string dem_gdp =
            "void hf::nemochonk::(anonymous namespace)::gdp_decode_fused_h3_batch_parallel_kernel<true, true, true, true>"
            "(float const*, float const*, float*, float const*, float const*, float const*, float const*, bool, float, float, "
            "float*, float*, int, int, int, int, unsigned long, unsigned long, float const*, float const*, float, float, "
            "int const*, int const*, hf::nemochonk::BatchGdpDeltaOut, float*, float*, float const*, float const*, "
            "unsigned long, unsigned long, hf::nemochonk::BatchGdpDeltaOut, int const*, unsigned int const*, unsigned int const*, "
            "int, int, float)";
        const Signature s_gdp = parse_signature(dem_gdp);
        CHECK(!s_gdp.opaque && !s_gdp.uses_globals && s_gdp.args.size() == 38 &&
              s_gdp.args[24] == Arg::GdpDelta && s_gdp.args[31] == Arg::GdpDelta &&
              s_gdp.args[33] == Arg::Read && s_gdp.args[34] == Arg::Read,
              "W136-A gdp_decode_fused_h3_batch_parallel_kernel 38-arg parity");
        CHECK(classify_queue_affinity(dem_gdp, {}, {}) == QueueAffinity::Main, "W136-A GDP stays Main");

        const std::string dem_w136c =
            "void hf::nemochonk::w136c_bf16_pair_fullocc_kernel<true>"
            "(unsigned short const*, int, float*, unsigned short const*, int, float*, float const*, int, int)";
        const Signature s_c = parse_signature(dem_w136c);
        CHECK(!s_c.opaque && !s_c.uses_globals && s_c.args.size() == 9 &&
              s_c.args[0] == Arg::Read && s_c.args[2] == Arg::Write &&
              s_c.args[3] == Arg::Read && s_c.args[5] == Arg::Write && s_c.args[6] == Arg::Read,
              "W136-C w136c_bf16_pair_fullocc_kernel 9-arg RW parity");
        CHECK(is_known_mtp_kernel(dem_w136c), "W136-C registered in kMtpKnownKernels");
    }

    // -----------------------------------------------------------------------
    // 5. W138-A MTP occupancy & W138-D V4 micro-loop & W138-G m1 dedup kernels
    // -----------------------------------------------------------------------
    {
        const std::string dem_in =
            "hf::nemochonk::w138a::input_kernel(unsigned short const*, float const*, int, int, "
            "int const*, int const*, float const*, float*, float*)";
        const std::string dem_an =
            "hf::nemochonk::w138a::add_norm_kernel(float*, float const*, float const*, float const*, "
            "float*, int const*, float*, float)";
        const Signature s_in = parse_signature(dem_in), s_an = parse_signature(dem_an);
        CHECK(!s_in.opaque && !s_in.uses_globals && s_in.args.size() == 9 &&
              s_in.args[7] == Arg::Write && s_in.args[8] == Arg::Write, "W138-A input_kernel parity");
        CHECK(!s_an.opaque && !s_an.uses_globals && s_an.args.size() == 8 &&
              s_an.args[0] == Arg::Write && s_an.args[4] == Arg::Write && s_an.args[6] == Arg::Write,
              "W138-A add_norm_kernel parity");
        CHECK(is_known_mtp_kernel(dem_in) && is_known_mtp_kernel(dem_an), "W138-A recognized as MTP kernels");
        CHECK(!is_known_mtp_kernel("other_ns::input_kernel(float*)") &&
              !is_known_mtp_kernel("other_ns::add_norm_kernel(float*)"),
              "unrelated input_kernel/add_norm_kernel must NOT match W138-A MTP whitelist");

        const std::string dem_km =
            "hf::nemochonk::w138d::keep_and_mask(float const*, unsigned short*, unsigned char*, int)";
        const Signature s_km = parse_signature(dem_km);
        CHECK(!s_km.opaque && !s_km.uses_globals && s_km.args.size() == 4 &&
              s_km.args[0] == Arg::Read && s_km.args[1] == Arg::Write && s_km.args[2] == Arg::Write,
              "W138-D keep_and_mask parity");
        CHECK(classify_queue_affinity(dem_km, {}, {}) == QueueAffinity::RoutedMoE,
              "W138-D keep_and_mask classifies as RoutedMoE");

        const std::string dem_r1 =
            "void hf::nemochonk::v4_nested::dev_detail::v4_micro_reentry_s1_kernel<hf::nemochonk::v4_nested::FP24Planes>"
            "(hf::nemochonk::v4_nested::FP24Planes, float const*, float const*, float const*, float const*, int, float*, float*)";
        const std::string dem_c2 =
            "void hf::nemochonk::v4_nested::dev_detail::v4_micro_combine_s2_kernel<hf::nemochonk::v4_nested::FP24Planes, true, true>"
            "(float const*, hf::nemochonk::v4_nested::FP24Planes, float const*, float const*, float const*, float const*, "
            "float const*, float const*, float const*, float const*, float const*, float, int, float*, float, unsigned char*, "
            "float const*, float const*, float*, float const*, float const*, float*, float, bool, int const*)";
        const Signature s_r1 = parse_signature(dem_r1), s_c2 = parse_signature(dem_c2);
        CHECK(!s_r1.opaque && !s_r1.uses_globals && s_r1.args.size() == 8 && s_r1.args[0] == Arg::Fp24Planes,
              "W138-D v4_micro_reentry_s1_kernel FP24Planes parity");
        CHECK(!s_c2.opaque && !s_c2.uses_globals && s_c2.args.size() == 25 && s_c2.args[1] == Arg::Fp24Planes,
              "W138-D v4_micro_combine_s2_kernel FP24Planes parity");

        const std::string dem_dr =
            "hf::nemochonk::dsa_kv_stash_gather_m1_dedup_root_kernel"
            "(unsigned char const*, int const*, int const*, int const*, int const*, int const*, int const*, "
            "int const*, int const*, int, unsigned char*, unsigned long long*, int, int, int)";
        const std::string dem_dd =
            "hf::nemochonk::dsa_kv_stash_gather_m1_dedup_draft_kernel"
            "(unsigned char const*, int const*, int const*, int const*, int const*, int const*, int const*, "
            "int const*, int const*, int, unsigned char*, unsigned long long const*, int, int, int)";
        const Signature s_dr = parse_signature(dem_dr), s_dd = parse_signature(dem_dd);
        CHECK(!s_dr.opaque && !s_dr.uses_globals && s_dr.args.size() == 15 && s_dr.args[11] == Arg::Write,
              "W138-G dedup_root writes hash table at arg 11");
        CHECK(!s_dd.opaque && !s_dd.uses_globals && s_dd.args.size() == 15 && s_dd.args[11] == Arg::Read,
              "W138-G dedup_draft reads hash table at arg 11");
    }

    // -----------------------------------------------------------------------
    // 6. Newly unclassified POD & LastKV structs + conservative zero-sync pack
    // -----------------------------------------------------------------------
    {
        // W125-B / W138-C b4_compaction_baked_kernel: B4PktLayout + B4HardRows -> Arg::Value (known=true!)
        const std::string dem_cmp =
            "hf::nemochonk::b4_compaction_baked_kernel(unsigned char const*, unsigned char*, int, int, "
            "hf::nemochonk::w125b::B4PktLayout, hf::nemochonk::w125b::B4HardRows, int*, int*)";
        const Signature s_cmp = parse_signature(dem_cmp);
        CHECK(!s_cmp.opaque && !s_cmp.uses_globals && s_cmp.args.size() == 8 &&
              s_cmp.args[0] == Arg::Read && s_cmp.args[1] == Arg::Write &&
              s_cmp.args[4] == Arg::Value && s_cmp.args[5] == Arg::Value &&
              s_cmp.args[6] == Arg::Write && s_cmp.args[7] == Arg::Write,
              "b4_compaction_baked_kernel classified non-opaque with exact RW args");
        CHECK(parse_signature("void f(other::B4PktLayout)").opaque &&
              parse_signature("void f(other::B4HardRows)").opaque,
              "unqualified/foreign B4PktLayout/B4HardRows must stay opaque");

        // dsa_apply_tool_tombstone_mask_kernel: ToolTombstoneTable -> Arg::Value
        const std::string dem_tomb =
            "hf::nemochonk::dsa_apply_tool_tombstone_mask_kernel(int*, int const*, int const*, int, int, int, "
            "hf::nemochonk::tool_tombstone::ToolTombstoneTable, int, int const*)";
        const Signature s_tomb = parse_signature(dem_tomb);
        CHECK(!s_tomb.opaque && !s_tomb.uses_globals && s_tomb.args.size() == 9 &&
              s_tomb.args[0] == Arg::Write && s_tomb.args[6] == Arg::Value && s_tomb.args[8] == Arg::Read,
              "dsa_apply_tool_tombstone_mask_kernel classified non-opaque");
        CHECK(parse_signature("void f(other::ToolTombstoneTable)").opaque, "foreign ToolTombstoneTable stays opaque");

        // lastkv_online_lse_merge_kernel: MergeArgs -> Arg::LastKvMerge, FarLseBias -> Arg::Value
        const std::string dem_lkv =
            "hf::nemochonk::lastkv::lastkv_online_lse_merge_kernel("
            "hf::nemochonk::lastkv::MergeArgs, hf::nemochonk::lastkv::FarLseBias, int)";
        const Signature s_lkv = parse_signature(dem_lkv);
        CHECK(!s_lkv.opaque && !s_lkv.uses_globals && s_lkv.args.size() == 3 &&
              s_lkv.args[0] == Arg::LastKvMerge && s_lkv.args[1] == Arg::Value && s_lkv.args[2] == Arg::Value,
              "lastkv_online_lse_merge_kernel classified cleanly");
        CHECK(parse_signature("void f(other::MergeArgs)").opaque &&
              parse_signature("void f(other::FarLseBias)").opaque,
              "foreign MergeArgs/FarLseBias must stay opaque");
        hf::nemochonk::lastkv::MergeArgs ma{
            reinterpret_cast<const float*>(io0), reinterpret_cast<const float*>(io1),
            reinterpret_cast<const float*>(io2), reinterpret_cast<const float*>(io3),
            reinterpret_cast<float*>(io4),       reinterpret_cast<float*>(io5)};
        hf::nemochonk::lastkv::FarLseBias fb{};
        int rows = 12;
        void* lkv_args[3] = {&ma, &fb, &rows};
        std::vector<Access> acc_lkv;
        CHECK(collect_accesses(s_lkv, lkv_args, resolve, acc_lkv) && acc_lkv.size() == 6 &&
              !acc_lkv[0].write && !acc_lkv[1].write && !acc_lkv[2].write && !acc_lkv[3].write &&
              acc_lkv[4].write && acc_lkv[5].write,
              "LastKvMerge extracts exact 4 Read + 2 Write regions");
        ma.lse_out = reinterpret_cast<float*>(outside);
        CHECK(!collect_accesses(s_lkv, lkv_args, resolve, acc_lkv),
              "LastKvMerge must fail closed if any member pointer is outside known regions");

        // pro7_prefix_partials: Pro7Codebook -> Arg::Value
        const std::string dem_p7 =
            "hf::nemochonk::pro7_prefix_partials(unsigned char const*, int, int, float const*, bool, "
            "hf::nemochonk::Pro7Codebook, float*)";
        const Signature s_p7 = parse_signature(dem_p7);
        CHECK(!s_p7.opaque && !s_p7.uses_globals && s_p7.args.size() == 7 &&
              s_p7.args[5] == Arg::Value && s_p7.args[6] == Arg::Write,
              "pro7_prefix_partials classified non-opaque");

        // W134-C/W135-C/W137-B/W137-D zero-sync gate vs pack
        const std::string dem_gate =
            "hf::nemochonk::(anonymous namespace)::batch_mtp_draft_step_advance_and_gate_kernel("
            "hf::nemochonk::BatchMtpDraftCtrl*, int const*, float const*, int, int, float, float, float, bool, bool, float)";
        const Signature s_gate = parse_signature(dem_gate);
        CHECK(!s_gate.opaque && !s_gate.uses_globals && s_gate.args.size() == 11 && s_gate.args[0] == Arg::Write,
              "batch_mtp_draft_step_advance_and_gate_kernel classified non-opaque");
        const std::string dem_pack =
            "hf::nemochonk::(anonymous namespace)::w134c_pack_verify_draft_pkt_kernel("
            "hf::nemochonk::BatchMtpDraftCtrl const*, int*, int*, int const*, int*, int const*, int, int, int, bool, "
            "hf::nemochonk::w135c::LivePhaseArgs, float*, unsigned char*, hf::nemochonk::RuntimeLoRASlotDesc const**)";
        CHECK(parse_signature(dem_pack).opaque,
              "w134c_pack_verify_draft_pkt_kernel MUST stay conservative opaque (pointer-bearing LivePhaseArgs + double-ptr write)");
    }

    // -----------------------------------------------------------------------
    // 7. M=9..12 trunk scratch narrowing for nemochonk_wht128_in_f32_to_f16_kernel & FFN WHT siblings
    // -----------------------------------------------------------------------
    {
        const std::string dem_wht =
            "hf::nemochonk::nemochonk_wht128_in_f32_to_f16_kernel(float const*, __half const*, __half*, int, int)";
        const Signature s_wht = parse_signature(dem_wht);
        const void *x0 = io0, *x1 = io1, *suh = io2;
        void *slot_a = scratch + trunk_scratch_slot_offset(TrunkScratchSlot::DsaKv);    // +8 MiB
        void *slot_b = scratch + trunk_scratch_slot_offset(TrunkScratchSlot::IdxWk);    // +20 MiB
        int M = 12, K = 3072;
        void* aw0[5] = {&x0, &suh, &slot_a, &M, &K};
        void* aw1[5] = {&x1, &suh, &slot_b, &M, &K};
        std::vector<Access> acc_a, acc_b, acc_a_nonarrow, acc_b_nonarrow;
        CHECK(collect_accesses(s_wht, aw0, resolve, acc_a, true, dem_wht, false, true, 16) &&
              collect_accesses(s_wht, aw1, resolve, acc_b, true, dem_wht, false, true, 16),
              "nemochonk_wht128_in_f32_to_f16_kernel collect");
        CHECK(acc_a[2].r.hi - acc_a[2].r.lo == size_t(M) * size_t(K) * sizeof(uint16_t),
              "nemochonk_wht128_in_f32_to_f16_kernel narrowed to M*K*2 bytes");
        CHECK(plan_levels({PlanItem{acc_a, true, 256}, PlanItem{acc_b, true, 256}}, 4).levels == 1,
              "disjoint TrunkScratchSlot WHT-in kernels at M=12 must share 1 level");
        // Without trunk narrowing, both claim full 40 MiB d_scratch_bf16_ -> 2 barriers!
        CHECK(collect_accesses(s_wht, aw0, resolve, acc_a_nonarrow, true, dem_wht, false, false, 16) &&
              collect_accesses(s_wht, aw1, resolve, acc_b_nonarrow, true, dem_wht, false, false, 16) &&
              plan_levels({PlanItem{acc_a_nonarrow, true, 256}, PlanItem{acc_b_nonarrow, true, 256}}, 4).levels == 2,
              "allow_trunk_narrow=false must keep full region (2 barriers)");
        // Same slot overlap -> MUST serialize even with allow_trunk_narrow=true!
        void* slot_a_ov = static_cast<char*>(slot_a) + 1024;
        void* aw1_ov[5] = {&x1, &suh, &slot_a_ov, &M, &K};
        std::vector<Access> acc_ov;
        CHECK(collect_accesses(s_wht, aw1_ov, resolve, acc_ov, true, dem_wht, false, true, 16) &&
              plan_levels({PlanItem{acc_a, true, 256}, PlanItem{acc_ov, true, 256}}, 4).levels == 2,
              "overlapping WHT-in slices MUST serialize (no false barrier elision)");
        // Non-128-multiple K -> fail closed to full region!
        int bad_K = 3000;
        void* aw_badk[5] = {&x1, &suh, &slot_b, &M, &bad_K};
        std::vector<Access> acc_badk;
        CHECK(collect_accesses(s_wht, aw_badk, resolve, acc_badk, true, dem_wht, false, true, 16) &&
              (acc_badk[2].r.hi - acc_badk[2].r.lo) == (40ULL << 20),
              "non-128-multiple K must fail closed to full scratch region");

        // Clamped-ReLU2 WHT-in siblings
        const std::string dem_r2 =
            "hf::nemochonk::nemochonk_clamped_relu2_wht128_in_f32_to_f16_kernel(float const*, __half const*, __half*, int, int, float)";
        const std::string dem_r2_ip =
            "hf::nemochonk::nemochonk_clamped_relu2_wht128_in_f16_inplace_kernel(__half*, __half const*, int, int, float)";
        float cs = 16.0f;
        int K_ff = 4096;
        void* ar2[6] = {&x0, &suh, &slot_a, &M, &K_ff, &cs};
        void* ar2_ip[5] = {&slot_b, &suh, &M, &K_ff, &cs};
        std::vector<Access> acc_r2, acc_r2_ip;
        CHECK(collect_accesses(parse_signature(dem_r2), ar2, resolve, acc_r2, true, dem_r2, false, true, 16) &&
              collect_accesses(parse_signature(dem_r2_ip), ar2_ip, resolve, acc_r2_ip, true, dem_r2_ip, false, true, 16) &&
              acc_r2[2].r.hi - acc_r2[2].r.lo == size_t(M) * size_t(K_ff) * sizeof(uint16_t) &&
              acc_r2_ip[0].r.hi - acc_r2_ip[0].r.lo == size_t(M) * size_t(K_ff) * sizeof(uint16_t) &&
              plan_levels({PlanItem{acc_r2, true, 256}, PlanItem{acc_r2_ip, true, 256}}, 4).levels == 1,
              "clamped_relu2_wht128 siblings narrowed cleanly across disjoint TrunkScratchSlots");
    }
    std::printf("wave136..140 kernels: signature/RW/narrow/global/bank/tail checks complete\n");
}

int main(int argc, char** argv) {
    test_signatures();
    test_group_rule();
    test_level_order();
    test_collect_and_regions();
    test_wave136_140_kernels();
    test_global_guard(argc > 1 ? argv[1] : "");
    std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
