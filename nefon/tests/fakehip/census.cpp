// census <model> <max_seq> <chunk> <prompt tokens> <K> [top]
// Runs the real engine on the fake HIP runtime and lists every kernel start, copy and wait of a prefill, an M=1 step, a
// verify pass and an MTP draft. TURN=<n> adds a follow-up prompt. DUMP, DUMP1, DUMPM, DUMPP and DUMPT name files for
// the kernel lists of verify, M=1, MTP, prefill and turn; REGS writes the arena regions.
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>
#include <random>
#include <chrono>
#include <filesystem>
#include <regex>
#include "json.hpp"
#define private public
#include "nemochonk_engine.hpp"
#undef private
#include "fakehip.h"
#include <algorithm>
#include <cstdio>
#include <map>
using namespace hf::nemochonk;
struct Sum {
    long graphs = 0, kg = 0, ke = 0, syncs = 0, waits = 0;
    long n[4] = {0};
    double mb[4] = {0};
    std::map<std::string, std::array<long, 3>> by;
};
static Sum summarize(const std::vector<fh::Op>& ops) {
    Sum s;
    for (auto& o : ops) switch (o.kind) {
            case fh::Op::Kernel: {
                (o.in_graph ? s.kg : s.ke)++;
                auto& b = s.by[o.name];
                b[0]++;
                if (o.host_args) b[1]++;
                b[2] = (long)o.grid[0] * o.grid[1] * o.grid[2];
            } break;
            case fh::Op::Graph: s.graphs++; break;
            case fh::Op::Sync: s.syncs++; break;
            case fh::Op::Wait: s.waits++; break;
            case fh::Op::H2D:
            case fh::Op::D2H:
            case fh::Op::D2D:
            case fh::Op::H2H:
                s.n[o.kind - fh::Op::H2D]++;
                s.mb[o.kind - fh::Op::H2D] += o.bytes / 1e6;
                break;
            default: break;
        }
    return s;
}
static void dump(const char* path, const std::vector<fh::Op>& ops) {
    FILE* f = fopen(path, "w");
    if (!f) return;
    std::vector<fh::Region> r = fh::regions();
    std::sort(r.begin(), r.end(), [](auto& a, auto& b) { return a.p < b.p; });
    auto reg = [&](const void* p) -> std::string {
        auto it = std::upper_bound(r.begin(), r.end(), p, [](const void* a, const fh::Region& b) { return a < b.p; });
        auto other = [&]() {
            uintptr_t b = fh::alloc_base(p);
            char q[64];
            snprintf(q, 64, "@%lx+%ld", (long)b, (long)((uintptr_t)p - b));
            return std::string(q);
        };
        if (it == r.begin()) return other();
        --it;
        if (p >= (char*)it->p + it->n) return other();
        return it->tag + "+" + std::to_string((char*)p - (char*)it->p);
    };
    const auto row = [&](FILE* f, const fh::Op& o) {
        fprintf(f, "%d\t%s\t%d\t%ld\t%zu", (int)o.kind, (o.any_order ? "~" + o.name : o.name).c_str(), (int)o.in_graph,
                (long)o.grid[0] * o.grid[1] * o.grid[2], o.bytes);
        if (o.kind == fh::Op::Kernel)
            for (auto& a : o.args) {
                std::string t = reg(a.first);
                fprintf(f, "\t%c%p|%s%s", a.second ? 'W' : 'R', a.first, fh::is_host(a.first) ? "HOST" : "", t.c_str());
            }
        else if (o.dst || o.src) fprintf(f, "\tW%p|%s\tR%p|%s", o.dst, reg(o.dst).c_str(), o.src, reg(o.src).c_str());
        if (o.kind == fh::Op::Kernel && o.bank >= 0) fprintf(f, "\tB%d", o.bank);
        if (o.kind == fh::Op::Kernel && o.tail_counter) { // lower case: buffers of the fused residual update
            fprintf(f, "\tT%p:%d", o.tail_counter, o.tail_total);
            for (auto& a : o.tail_args) fprintf(f, "\t%c%p|%s%s", a.second ? 'w' : 'r', a.first, fh::is_host(a.first) ? "HOST" : "", reg(a.first).c_str());
        }
        if (o.kind == fh::Op::Kernel && !o.lora.empty()) { // q, u: buffers of the fused LoRA stage 2, read and written
            fprintf(f, "\t%s", o.lora.c_str());
            for (auto& a : o.lora_args) fprintf(f, "\t%c%p|%s%s", a.second ? 'u' : 'q', a.first, fh::is_host(a.first) ? "HOST" : "", reg(a.first).c_str());
        }
        if (o.kind == fh::Op::Kernel) fprintf(f, "\t#%ld", o.seq);
        fputc('\n', f);
    };
    for (auto& o : ops) row(f, o);
    fclose(f);
    f = fopen((std::string(path) + ".orig").c_str(), "w"); // the graphs before they were sorted, for ordercheck.py
    if (!f) return;
    for (auto& o : ops) {
        if (o.kind != fh::Op::Graph) continue;
        row(f, o);
        if (o.original) for (auto& q : *o.original) row(f, q);
    }
    fclose(f);
}
static void show(const char* t, const Sum& s, int top) {
    std::printf(
        "== %-26s graphLaunch=%ld kernels(graph)=%ld kernels(eager)=%ld syncs=%ld waits=%ld | H2D %ld/%.2f MB  D2H "
        "%ld/%.2f MB  D2D %ld/%.2f MB\n",
        t, s.graphs, s.kg, s.ke, s.syncs, s.waits, s.n[0], s.mb[0], s.n[1], s.mb[1], s.n[2], s.mb[2]);
    std::vector<std::pair<std::string, std::array<long, 3>>> v(s.by.begin(), s.by.end());
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second[0] > b.second[0]; });
    long host = 0;
    for (auto& x : v) host += x.second[1];
    std::printf("   kernels touching host memory: %ld\n", host);
    for (int i = 0; i < (int)v.size() && i < top; ++i)
        std::printf("   %5ld x %-78.78s host=%ld grid=%ld\n", v[i].second[0], v[i].first.c_str(), v[i].second[1],
                    v[i].second[2]);
}
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    NemoChonkInitOptions o;
    o.max_seq_len = atoi(argv[2]);
    o.prefill_chunk = atoi(argv[3]);
    o.prefix_kv_budget_gb = 0.0f;
    o.kv_cache_mode = "k4v2";
    const int N = atoi(argv[4]), K = atoi(argv[5]), top = argc > 6 ? atoi(argv[6]) : 12;
    NemoChonkEngine e;
    e.init(argv[1], o);
    if (auto* p = reinterpret_cast<uint8_t*>(e.d_moe_branch_scratch_)) { // NEFON_GRAPH_LEVEL_ORDER=1 cuts them out of scratch_bf16
        fh::regions().push_back({"moe_branch_pool", p - (16 << 20), 16 << 20});
        fh::regions().push_back({"moe_branch_gemm", p, 16 << 20});
    }
    std::printf("dev_used %.1f MiB host_pinned %.1f MiB kv_is_host=%d idx_int4=%d sb=%d verify_graphs=%d\n",
                fh::dev_used / 1048576.0, fh::host_used / 1048576.0, e.dsa_kv_is_host(), e.idx_int4(),
                e.moe_super_batch(), e.verify_graphs_enabled());
    std::vector<int64_t> t(N);
    for (int i = 0; i < N; ++i) t[i] = 1000 + (i * 7919) % 100000;
    if (getenv("REGS")) {
        FILE* f = fopen(getenv("REGS"), "w");
        for (auto& r : fh::regions()) std::fprintf(f, "%s\t%p\t%zu\n", r.tag.c_str(), r.p, r.n);
        fclose(f);
    }
    fh::start();
    e.eval_prefill(t.data(), N);
    {
        auto ops = fh::stop();
        show("prefill", summarize(ops), top);
        if (getenv("DUMPP")) dump(getenv("DUMPP"), ops);
    }
    int pos = N;
    for (int r = 0; r < 3; ++r) {
        fh::start();
        e.eval_step(5, pos, false);
        ++pos;
        auto ops = fh::stop();
        if (r == 2) {
            show("eval_step M=1", summarize(ops), top);
            if (getenv("DUMP1")) dump(getenv("DUMP1"), ops);
        }
    }
    std::vector<int64_t> d(K, 7);
    for (int r = 0; r < 4; ++r) {
        fh::start();
        auto vr = e.verify_draft_tokens(5, d.data(), K, false);
        auto ops = fh::stop();
        if (r == 3) {
            std::printf("   (accepted=%d)\n", vr.accepted);
            show("verify M=K+1", summarize(ops), top);
            if (getenv("DUMP")) dump(getenv("DUMP"), ops);
        }
    }
    {
        std::vector<int64_t> out;
        for (int r = 0; r < 3; ++r) {
            fh::start();
            int k = e.draft_mtp(5, 0, K, out);
            auto ops = fh::stop();
            if (r == 2) {
                std::printf("   (draft_mtp k=%d)\n", k);
                show("draft_mtp", summarize(ops), top);
                if (getenv("DUMPM")) dump(getenv("DUMPM"), ops);
            }
        }
    }
    if (getenv("TURN")) {
        int n2 = atoi(getenv("TURN"));
        std::vector<int64_t> u(t);
        u.resize(e.cur_pos_ + n2);
        for (size_t i = N; i < u.size(); ++i) u[i] = 2000 + (i * 7877) % 90000;
        const int p0 = e.cur_pos_;
        fh::start();
        e.eval_prefill(u.data(), (int)u.size(), p0);
        auto ops = fh::stop();
        std::printf("   (turn: %d tokens from %d, now %d)\n", n2, p0, e.cur_pos_);
        show("turn-prefill", summarize(ops), top);
        if (getenv("DUMPT")) dump(getenv("DUMPT"), ops);
    }
    std::fflush(stdout);
    _Exit(0);
}
