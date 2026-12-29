// Native-Linux pack / E: CPU test of the Tier-2 refinements in nemochonk_aql_replay (level_schedule, one_acquire_per_wave,
// serialize). Random programs are compiled and then run on a small model of an AQL queue that knows nothing about the
// compiler: packets start in order, a barrier packet waits for everything before it, durations are random, and a read
// sees a write only if the writer released and an acquire fence ran between the end of the writer and the start of the reader.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Iinclude tests/test_aql_replay_waves_cpu.cpp csrc/nemochonk/nemochonk_aql_replay.cpp
#include "nemochonk_aql_replay.hpp"

#include <algorithm>
#include <cstdio>
#include <random>

using namespace hf::nemochonk::aql_replay;

namespace {
long g_checks = 0, g_fails = 0;
void check(bool ok, const char* what, int prog) {
    ++g_checks;
    if (!ok && ++g_fails <= 20) std::printf("FAIL program %d: %s\n", prog, what);
}

struct Program {
    DependencyDag dag;
    std::vector<uint8_t> before; // before[a * n + b]: a must finish before b starts
    std::vector<uint8_t> data;   // data[a * n + b]: b must also see what a wrote
};

Program make_program(std::mt19937& rng) {
    const auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
    Program p;
    const int n = 1 + pick(48), buffers = 1 + pick(14), max_acc = 1 + pick(4), explicit_pct = pick(3) * 15, serial_pct = pick(3) * 4;
    for (int i = 0; i < n; ++i) {
        AqlNodeSpec s;
        s.node_id = static_cast<uint32_t>(i);
        s.kernel_object = 0x1000u + 64u * static_cast<unsigned>(i);
        s.kernarg_size = 8u * static_cast<unsigned>(pick(30));
        s.serialize = pick(100) < serial_pct;
        if (!s.serialize)
            for (int k = pick(max_acc + 1); k > 0; --k) s.buffer_accesses.push_back({static_cast<uint64_t>(pick(buffers)), pick(3) == 0});
        p.dag.nodes.push_back(s);
    }
    for (int b = 1; b < n; ++b)
        if (pick(100) < explicit_pct) p.dag.edges.push_back({static_cast<uint32_t>(pick(b)), static_cast<uint32_t>(b)});
    p.before.assign(static_cast<size_t>(n * n), 0);
    p.data = p.before;
    for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b) {
            const auto &x = p.dag.nodes[size_t(a)], &y = p.dag.nodes[size_t(b)];
            bool order = x.serialize || y.serialize, sees = order;
            for (const auto& i : x.buffer_accesses)
                for (const auto& j : y.buffer_accesses)
                    if (i.buffer_id == j.buffer_id) {
                        order |= i.is_write || j.is_write;
                        sees |= i.is_write;
                    }
            p.before[size_t(a * n + b)] = order;
            p.data[size_t(a * n + b)] = sees;
        }
    for (const auto& e : p.dag.edges) p.before[e.producer * size_t(n) + e.consumer] = p.data[e.producer * size_t(n) + e.consumer] = 1;
    return p;
}

int longest_chain(const Program& p) {
    const size_t n = p.dag.nodes.size();
    std::vector<int> d(n, 1);
    for (size_t b = 0; b < n; ++b)
        for (size_t a = 0; a < b; ++a)
            if (p.before[a * n + b]) d[b] = std::max(d[b], d[a] + 1);
    return *std::max_element(d.begin(), d.end());
}

void run(const Program& p, const AqlReplayPlan& plan, std::mt19937& rng, int prog) {
    const size_t n = p.dag.nodes.size();
    std::vector<double> start(n), end(n);  // by position in the queue
    double launched = 0, all_done = 0;
    for (size_t i = 0; i < n; ++i) {
        const double dur = rng() % 4 == 0 ? 1000.0 * (rng() % 50) : 1.0 + rng() % 10;
        start[i] = header_barrier(plan.packets[i].header) ? std::max(launched, all_done) : launched;
        end[i] = start[i] + dur;
        launched = start[i];
        all_done = std::max(all_done, end[i]);
    }
    for (size_t j = 0; j < n; ++j)
        for (size_t i = 0; i < n; ++i) {
            const size_t a = plan.exec_order[i], b = plan.exec_order[j];
            if (!p.before[a * n + b]) continue;
            check(i < j, "order of two dependent nodes", prog);
            check(end[i] <= start[j], "a dependent node starts too early", prog);
            if (!p.data[a * n + b]) continue;
            check(header_release(plan.packets[i].header) != AqlFenceScope::None, "writer without release", prog);
            bool seen = false;
            for (size_t k = i + 1; k <= j && !seen; ++k)
                seen = header_acquire(plan.packets[k].header) != AqlFenceScope::None && start[k] >= end[i];
            check(seen, "no acquire between writer and reader", prog);
        }
    check(n == 1 || header_barrier(plan.packets[n - 1].header), "last packet needs the barrier bit", prog);
    check(header_acquire(plan.packets[0].header) == AqlFenceScope::System, "first packet acquires at system scope", prog);
    check(header_release(plan.packets[n - 1].header) == AqlFenceScope::System, "last packet releases at system scope", prog);
}
} // namespace

int main() {
    std::mt19937 rng(20261228);
    long waves_in_order = 0, waves_levels = 0, acquires_all = 0, acquires_one = 0;
    for (int prog = 0; prog < 6000; ++prog) {
        const Program p = make_program(rng);
        for (int o = 0; o < 4; ++o) {
            AqlCompileOptions opt;
            opt.level_schedule = (o & 1) != 0;
            opt.one_acquire_per_wave = (o & 2) != 0;
            AqlReplayPlan plan;
            std::string err;
            const bool ok = compile_aql_template(p.dag, AqlReplayMode::Tier2Coalesced, &plan, &err, opt);
            check(ok, err.c_str(), prog);
            if (!ok) continue;
            for (int r = 0; r < 3; ++r) run(p, plan, rng, prog);
            const int waves = 1 + static_cast<int>(plan.stats.barrier_bit_count);
            if (opt.level_schedule) {
                const int chain = longest_chain(p);
                // The last packet always has the barrier bit, which can add one wave.
                check(waves == chain || (waves == chain + 1 && p.dag.nodes.size() > 1), "one wave per dependency level", prog);
            }
            (opt.level_schedule ? waves_levels : waves_in_order) += waves;
            (opt.one_acquire_per_wave ? acquires_one : acquires_all) += plan.stats.acquire_agent_count + plan.stats.acquire_system_count;

            // The plan must not validate once a needed fence or barrier is gone.
            const size_t n = p.dag.nodes.size();
            const size_t i = rng() % n;
            AqlReplayPlan bad = plan;
            const uint16_t h = bad.packets[i].header;
            const bool drop_barrier = (rng() & 1u) != 0u;
            bad.packets[i].header = make_aql_header(AqlPacketType::KernelDispatch, header_barrier(h) && !drop_barrier,
                                                    drop_barrier ? header_acquire(h) : AqlFenceScope::None, header_release(h));
            if (bad.packets[i].header != h && validate_aql_plan(p.dag, bad, &err)) {
                // Accepted: then the changed plan has to be correct on the queue model as well.
                const long before = g_fails;
                run(p, bad, rng, prog);
                check(g_fails == before, "validator accepts a broken plan", prog);
            }
        }
    }
    // Wave-77 P0-(a) fuzz: verify dedicated trailing BARRIER_AND completion barrier across 500 random programs.
    for (int prog = 0; prog < 500; ++prog) {
        const Program p = make_program(rng);
        AqlCompileOptions opt;
        opt.level_schedule = true;
        opt.one_acquire_per_wave = true;
        opt.append_completion_barrier = true;
        AqlReplayPlan plan;
        std::string err;
        const bool ok = compile_aql_template(p.dag, AqlReplayMode::Tier2Coalesced, &plan, &err, opt);
        check(ok, err.c_str(), prog);
        if (!ok) continue;
        const size_t n = p.dag.nodes.size();
        check(plan.packets.size() == n + 1u && plan.stats.standalone_barrier_packets == 1u,
              "trailing BARRIER_AND packet appended", prog);
        const auto& tail = plan.packets[n];
        check(header_type(tail.header) == AqlPacketType::BarrierAnd && header_barrier(tail.header) &&
                  header_release(tail.header) == AqlFenceScope::System,
              "trailing BARRIER_AND enforces BARRIER=1 and SYSTEM release", prog);
        // Simulate queue execution and confirm trailing BARRIER_AND finishes >= every dispatch end time.
        double launched = 0.0, all_done = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double dur = rng() % 4 == 0 ? 1000.0 * (rng() % 50) : 1.0 + rng() % 10;
            const double st = header_barrier(plan.packets[i].header) ? std::max(launched, all_done) : launched;
            launched = st;
            all_done = std::max(all_done, st + dur);
        }
        const double comp_t = header_barrier(tail.header) ? std::max(launched, all_done) : launched;
        check(comp_t >= all_done, "completion barrier waits for every slow parallel leaf", prog);
    }
    std::printf("%s: %ld checks, %ld failures; waves %ld in input order, %ld by level; acquires %ld, %ld with one per wave\n",
                g_fails ? "FAIL" : "PASS", g_checks, g_fails, waves_in_order, waves_levels, acquires_all, acquires_one);
    return g_fails ? 1 : 0;
}
