#include "nemochonk_w132_a_per_row_lora.hpp"
#include "nemochonk_w110_b4_spec_revive.hpp"
#include "graph_lora_fusion.hpp"
#include "settings_registry.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cstdio>
#include <set>
#include <string_view>

namespace wave = hf::nemochonk::w132a;
using Row = wave::RuntimeLoRASlotDesc;

static void parity(int m) {
    // Independent single-adapter factors, including a think-to-answer transition.
    struct Factors { float a[40][2], b[40][2]; };
    Factors weights[4]{};
    const Factors* tables[] = {nullptr, weights + 1, weights + 2, weights + 3};
    for (int id = 1; id <= 3; ++id) {
        for (int k = 0; k < 40; ++k) {
            weights[id].a[k][0] = float(id + k);
            weights[id].a[k][1] = float(id - k);
            weights[id].b[k][0] = float(k + 1);
            weights[id].b[k][1] = float(-id);
        }
    }
    const Row slots[] = {{}, {1, 40, 1, 0}, {2, 40, 1, 0}, {3, 32, 1, 0}};
    const int order[] = {2, 0, 3, 1};
    const uint32_t gates[] = {0, 2, 1, 0};
    for (int r = 0; r < m; ++r) {
        const int id = order[r / (m / 4)];
        const bool think = r % (m / 4) == 0;
        const auto* f = wave::resolve_row(slots[id], think ? 1 : 2, gates[id], tables);
        const float x = float(r + 1), y = -0.5f;
        float tmp[40]{};
        if (f) for (int k = 0; k < slots[id].rank; ++k)
            tmp[k] = f->a[k][0] * x + f->a[k][1] * y;
        for (int j = 0; j < 2; ++j) {
            float actual = y;
            if (f) for (int k = 0; k < slots[id].rank; ++k)
                actual += tmp[k] * f->b[k][j];
            float ref = y;
            if ((id == 1 && !think) || (id == 2 && think) || id == 3) {
                for (int k = 0; k < (id == 3 ? 32 : 40); ++k)
                    ref += ((id+k)*x + (id-k)*y) * (j == 0 ? k+1 : -id);
            }
            assert(std::bit_cast<uint32_t>(actual) == std::bit_cast<uint32_t>(ref));
        }
    }
}

int main() {
    parity(12);
    parity(16);
    assert(wave::compatible(true, true, 0, .18, 128u << 20, 1, 40));
    assert(!wave::compatible(true, true, 1, .1, 0, 1, 40));
    assert(!wave::compatible(false, true, 0, .1, 0, 1, 40));
    assert(!wave::compatible(true, false, 0, .1, 0, 1, 40));
    assert(!wave::compatible(true, true, 0, .181, 0, 1, 40));
    assert(!wave::compatible(true, true, 0, .1, 193u << 20, 1, 40));
    assert(!wave::compatible(true, true, 0, .1, 0, 256, 40));
    namespace legacy = hf::nemochonk::w110c;
    legacy::SlotLoraStep steps[4]{};
    for (int i = 0; i < 4; ++i) steps[i] = {i, 2, int(i == 0), 4, i == 0};
    uint8_t parked[4]{};
    Row slots[] = {{1, 40, 1, 0}, {}, {}, {}};
    assert(!wave::can_unpark(false, slots));
    assert(legacy::choose_step_lora_adapter(steps, 4, parked).park_any);
    assert(!parked[0] && parked[1] && parked[2] && parked[3]);
    assert(wave::can_unpark(true, slots));
    for (int i = 1; i < 4; ++i) slots[i] = {uint8_t(i + 1), 16, 1, 0};
    assert(wave::can_unpark(true, slots));
    slots[2].rank = 0;
    assert(!wave::can_unpark(true, slots));

    const uint32_t hits[] = {0, 1, 25, 26, 0, UINT32_MAX};
    const auto stats = wave::summarize(hits);
    assert(stats.total_hits == uint64_t(UINT32_MAX) + 52);
    assert(stats.zero_hit_experts == 2 && stats.le25_hit_experts == 4);
    assert(!hf::any_order::parse_signature(
        "void hf::nemochonk::w132_expert_hits_kernel(int const*, int, int, unsigned int*)").opaque);
    // The global-table tail optimizer must never replace a row-indexed stage.
    for (bool mixed : {false, true}) {
        const std::string flag = mixed ? "true" : "false";
        const std::string tables = "(ns::RuntimeLoRASlotDesc const*, ns::RuntimeLoRASlotDesc const*, "
                                   "ns::RuntimeLoRASlotDesc const* const*, int, float const*, float*, int, int, int, ";
        for (auto signature : {
                "void ns::runtime_lora_3slot_stage1_mtiled_shfl_kernel<128,1,true,false,false," +
                    flag + ">" + tables + "unsigned char const*, int const*)",
                "void ns::runtime_lora_3slot_stage2_mtiled_bt_kernel<128,64,false," +
                    flag + ">" + tables + "int, float, unsigned char const*, int const*)"}) {
            const auto parsed = hf::any_order::parse_signature(signature);
            assert(!parsed.opaque);
            assert((hf::any_order::lora_layout(signature, parsed) == nullptr) == mixed);
        }
    }
    std::set<std::string_view> names;
    int found = 0;
    for (const auto& spec : hf::settings::registry()) {
        const std::string_view name(spec.name);
        assert(names.insert(name).second);
        if (name == "NEFON_B4_PER_ROW_TASK_LORA" || name == "NEFON_EXPERT_HIT_COUNTERS") {
            assert(spec.type == hf::settings::Type::Bool && std::string_view(spec.default_value) == "0");
            ++found;
        }
    }
    assert(found == 2);
    std::printf("PASS M=12/16, admission, W110-C, histogram, %zu unique settings\n", names.size());
}
