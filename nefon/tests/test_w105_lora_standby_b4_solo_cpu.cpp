#include "nemochonk_generation_policy.hpp"
#include "nemochonk_schnellspur.hpp"
#include "settings_registry.hpp"

#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace hf::nemochonk;

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", message);
        std::abort();
    }
}

int main() {
    for (unsigned bits = 0; bits < 16; ++bits) {
        RuntimeLoRAState state{bool(bits & 1), int((bits >> 1) & 1), bool(bits & 4), bool(bits & 8)};
        const bool base = bits <= 1;
        check(state.has_any_runtime_lora() == bool(bits & 13), "inventory");
        check(state.has_effective_runtime_lora() == !base, "dispatch");
        schnellspur::V4BurstPolicyInput in{};
        in.initialized = true;
        in.has_runtime_lora = state.has_effective_runtime_lora();
        in.max_chunk = in.v4_scratch_rows = in.draft_k + 1;
        check(schnellspur::can_verify_schnellspur(in) == base, "copy");
        in.v4_loop_enabled = true;
        check(!schnellspur::can_verify_schnellspur(in), "V4 blocks plain copy");
        check(schnellspur::v4_single_pass_burst_eligible(in) == base, "V4");
        check(schnellspur::can_verify_schnellspur_v4_two_stage(in, 5) == base, "two stage");
        check(!schnellspur::can_verify_schnellspur_v4_two_stage(in, 4), "short verify buffer");
        in.v4_skip_request_active = true;
        check(schnellspur::can_verify_schnellspur(in) == base, "effort none");
        in.batch_slab_mode = true;
        check(!schnellspur::can_verify_schnellspur(in), "slab guard");
    }
    RuntimeLoRAState swap{true, 0, false, false};
    for (int idx : {0, 1, 0, 3, 0}) {
        swap.active_index = idx;
        check(swap.has_any_runtime_lora() && swap.has_effective_runtime_lora() == (idx != 0), "rebind");
    }

    int rows = 0, accepted = 0;
    for (bool enabled : {false, true})
        for (size_t a = 0; a <= 4; ++a)
            for (size_t p = 0; p <= 5; ++p)
                for (size_t n = 0; n <= 5; ++n) {
                    if (should_bypass_hetero_for_solo(enabled, a, p, n)) {
                        check(enabled && a + p == 0 && n < 2, "busy bypass");
                        ++accepted;
                    }
                    ++rows;
                }
    check(accepted == 2, "both idle cases");

    std::atomic<size_t> count{0};
    auto handler = std::make_shared<GenerationRequestGuard>(count);
    auto provider = [handler]() mutable { handler.reset(); };
    handler.reset();
    check(count == 1, "deferred SSE");
    {
        std::barrier sync(8);
        std::vector<std::jthread> workers;
        for (int i = 0; i < 8; ++i) {
            workers.emplace_back([&] {
                for (int j = 0; j < 2000; ++j) {
                    GenerationRequestGuard request(count);
                    sync.arrive_and_wait();
                    check(count == 9 && !should_bypass_hetero_for_solo(true, 0, 0, count), "concurrent");
                    sync.arrive_and_wait();
                }
            });
        }
    }
    check(should_bypass_hetero_for_solo(true, 0, 0, count) && count == 1, "solo restored");
    provider();
    check(count == 0, "last SSE owner released");

    std::unordered_set<std::string_view> names;
    for (const auto& spec : hf::settings::registry()) {
        check(names.insert(spec.name).second, spec.name);
        if (std::string_view(spec.name) == "NEFON_HETERO_SOLO_BYPASS")
            check(spec.type == hf::settings::Type::Bool && std::string_view(spec.default_value) == "0", "default off");
    }
    check(names.contains("NEFON_HETERO_SOLO_BYPASS"), "registered");
    std::printf("PASS 16 LoRA states, 5 bindings, %d policy rows, 16000 guards, %zu keys\n", rows, names.size());
}
