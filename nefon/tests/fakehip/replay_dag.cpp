// Feeds a graph captured by the bench (census dump, see DUMP in census.cpp) into compile_aql_template() and prints how
// many barriers and fences the replay would send. The nodes carry the buffers they read and write, because a graph
// captured on one stream has only the trivial chain as explicit edges.
//   ./replay_dag v.tsv [chain]        chain = use the explicit chain of the capture instead of the buffers
#include "nemochonk_aql_replay.hpp"
#include "graph_any_order.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

using namespace hf::nemochonk::aql_replay;

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const bool chain = argc > 2 && !std::strcmp(argv[2], "chain");
    DependencyDag dag;
    std::ifstream in(argv[1]);
    int copies = 0;
    for (std::string line; std::getline(in, line);) {
        std::vector<std::string> f;
        std::stringstream ss(line);
        for (std::string x; std::getline(ss, x, '\t');) f.push_back(x);
        // 0 kernel, 2 H2D, 3 D2H, 4 D2D, 6 memset; column 2 = inside the graph
        if (f.size() < 3 || f[2] != "1" || (f[0] != "0" && f[0] != "2" && f[0] != "3" && f[0] != "4" && f[0] != "6")) continue;
        AqlNodeSpec s;
        s.node_id = static_cast<uint32_t>(dag.nodes.size());
        s.kernel_object = 1u + std::hash<std::string>{}(f[1]);
        s.kernarg_size = 256;
        if (f[0] != "0") ++copies;
        const auto touch = [&](const std::string& buffer, bool write) { s.buffer_accesses.push_back({std::hash<std::string>{}(buffer), write}); };
        for (size_t i = 5; i < f.size(); ++i) {
            const size_t bar = f[i].find('|');
            if (bar == std::string::npos || !std::strchr("RWrw", f[i][0])) continue; // lower case: residual update in the tail
            std::string reg = f[i].substr(bar + 1);
            if (const size_t plus = reg.rfind('+'); plus != std::string::npos) reg.resize(plus);
            touch(reg.empty() ? f[i].substr(1, bar - 1) : reg, f[i][0] == 'W' || f[i][0] == 'w');
        }
        for (size_t i = 5; i < f.size(); ++i) // counter bank of a split-K projection, shared by all kernels that use the same number
            if (f[i].size() > 1 && f[i][0] == 'B' && f[i].find_first_not_of("0123456789", 1) == std::string::npos) touch("counter bank " + f[i], true);
        for (std::string_view g : hf::any_order::kGlobalUsers)
            if (f[1].find(g) != std::string::npos) { touch("device globals", true); break; }
        if (chain && !dag.nodes.empty()) dag.edges.push_back({s.node_id - 1u, s.node_id});
        if (chain) s.buffer_accesses.clear();
        dag.nodes.push_back(std::move(s));
    }
    std::printf("%s: %zu nodes, %d of them copies or memsets\n", argv[1], dag.nodes.size(), copies);
    for (int o = 0; o < 4; ++o) {
        AqlCompileOptions opt;
        opt.level_schedule = (o & 1) != 0;
        opt.one_acquire_per_wave = (o & 2) != 0;
        AqlReplayPlan p;
        std::string err;
        if (!compile_aql_template(dag, AqlReplayMode::Tier2Coalesced, &p, &err, opt)) { std::printf("  %s\n", err.c_str()); return 1; }
        std::printf("  level_schedule=%d one_acquire_per_wave=%d: %u barriers, acquire %u system %u agent %u none, release %u agent %u none\n",
                    o & 1, o >> 1, p.stats.barrier_bit_count, p.stats.acquire_system_count, p.stats.acquire_agent_count,
                    p.stats.acquire_none_count, p.stats.release_agent_count, p.stats.release_none_count);
    }
    return 0;
}
