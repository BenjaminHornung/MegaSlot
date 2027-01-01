// Standalone Linux CPU test. Include the v1 contract directory and pass it as argv[1].
#include "nemochonk_lastkv_adapter.hpp"
#include "lastkv_nope_dsa_v1_header_draft.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>

#ifdef NDEBUG
#error Run the LastKV contract test with assertions enabled
#endif

namespace lk = hf::nemochonk::lastkv;
namespace ref = hf::core_v8::lastkv_v1;
using Json = nlohmann::json;

static void check_eden() {
    // All eight qo indices plus the layer-8 boundary, both signs per lane.
    int rows = 0;
    for (unsigned layer = 0; layer <= 8; ++layer) {
        for (int lane = 0; lane < 32; ++lane) {
            assert(lk::eden_rademacher_byte(layer, lk::key, lane) ==
                   ref::eden_rademacher_byte(layer, ref::kEdenRoleKey, lane));
            assert(lk::eden_rademacher_byte(layer, lk::value, lane) ==
                   ref::eden_rademacher_byte(layer, ref::kEdenRoleValue, lane));
            ++rows;
        }
        for (auto role : {lk::key, lk::value}) {
            lk::Head x{};
            // Basis vector at index 173 after signed normalized Hadamard rotation.
            const float sign = ref::eden_rademacher_byte(layer, role, 173 / 8) & (1 << (173 % 8)) ? 1 : -1;
            for (unsigned i = 0; i < 256; ++i)
                x[i] = (std::popcount(i & 173u) % 2 ? -sign : sign) / 16;
            lk::eden_unrotate(x, layer, role);
            for (int i = 0; i < 256; ++i) assert(x[i] == (i == 173));
        }
    }
    assert(rows == 288);
}

static void check_plan(const Json& contract, const char* mode, const lk::Adapter* a) {
    const auto& c = contract.at("memory_comparison").at(mode);
    const auto h = lk::health(a);
    assert(h.at("mode") == mode && h.at("enabled") == (a != nullptr));
    assert(h.at("device_active") == false && h.at("plan_only") == true);
    assert(h.at("donor_layers") == c.at("donor_qos"));
    assert(h.at("adapter_bytes") == c.at("adapter_bytes"));
    assert(h.at("slot_hot_cap") == c.at("xtx_b4_slot_hot_cap"));
    assert(h.at("hot_tokens_cap") == c.at("xtx_hot_tokens"));
    const auto saved = c.at("xtx_hot_budget_bytes").get<uint64_t>() -
                       c.at("finite_seq_bytes_xtx").at("131072").get<uint64_t>();
    const double mib = h.at("reclaim_mib");
    assert(mib * 1048576 == saved);
    assert(std::round(mib * 10000) / 10000 == c.at("xtx_hot_reclaim_at_131k_mib"));
}

static void rejects(const char* path) {
    try {
        (void)lk::load(path);
    } catch (const std::exception&) {
        return;
    }
    assert(false && "accepted corrupt adapter");
}

static void corrupt(const std::string& data) {
    auto* f = std::tmpfile();
    assert(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
    assert(std::fflush(f) == 0);
    rejects(("/proc/self/fd/" + std::to_string(fileno(f))).c_str());
    std::fclose(f);
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string dir = std::string(argv[1]) + "/";
    const auto contract = Json::parse(std::ifstream(dir + "contract_lastkv_nope_dsa_v1.json"));
    check_eden();
    assert(!lk::load(nullptr) && !lk::load(""));
    check_plan(contract, "full_8l", nullptr);
    rejects((dir + "missing.safetensors").c_str());
    for (auto mode : {"8to2l", "8to1l"}) {
        const auto& spec = contract.at("step0_artifacts").at(mode);
        const auto path = dir + spec.at("filename").get<std::string>();
        auto a = lk::load(path.c_str());
        check_plan(contract, mode, a.get());
        for (int q = 0; q < 8; ++q) {
            const int d = spec.at("consumer_to_donor").value(std::to_string(q), q);
            assert(lk::donor(a->mode, q) == d);
            auto& layer = a->layers[q];
            if (q == d) {
                assert(layer.m_k.empty() && layer.m_v.empty());
                continue;
            }
            lk::Head x{};
            for (int i = 0; i < 256; ++i) x[i] = (i - 128 + q) / 64.f;
            const auto qp = layer.project_query(x), op = layer.project_output(x);
            for (int i = 0; i < 256; ++i) {
                assert(std::abs(qp[i] - x[i]) <= 1e-6f);
                assert(std::abs(op[i] - x[i]) <= 1e-6f);
            }
            // Identity alone cannot expose a transposed or swapped matrix.
            layer.m_k[1] = 0x4000;
            layer.m_v[1] = 0x3f80;
            assert(layer.project_query(x)[0] == x[0] + 2 * x[1]);
            assert(layer.project_output(x)[1] == x[1] + x[0]);
        }
        std::ifstream in(path, std::ios::binary);
        const std::string bytes(std::istreambuf_iterator<char>(in), {});
        corrupt(bytes.substr(0, bytes.size() - 1));
        corrupt(bytes + "x");
        for (auto needle : {"step0_identity", "BF16", "m_k", "donor_qos"}) {
            auto bad = bytes;
            bad.at(bad.find(needle)) = 'X';
            corrupt(bad);
        }
        corrupt(std::string(bytes).replace(bytes.find("256,256"), 7, "256,255"));
        corrupt(std::string(bytes).replace(bytes.find("[0,4]"), 5, "[1,5]"));
        uint64_t len;
        std::memcpy(&len, bytes.data(), 8);
        auto duplicate = bytes;
        duplicate.insert(9, "\"__metadata__\":{},");
        const auto data_start = 8 + len;
        len += duplicate.size() - bytes.size();
        std::memcpy(duplicate.data(), &len, 8);
        corrupt(duplicate);
        auto control = bytes;
        control.at(data_start) ^= 1;
        corrupt(control);
        auto bad = bytes;
        bad.back() ^= 1;
        corrupt(bad);
        bad.assign(bytes);
        bad.replace(0, 8, 8, char(255));
        corrupt(bad);
        std::cout << mode << " PASS " << lk::health(a.get()) << '\n';
    }
    std::cout << "OFF, EDEN 288/288 (both roles), unrotate, projections, rejection PASS\n";
}
