#pragma once

#include "json.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace hf::nemochonk::lastkv {

enum class Mode { full_8l, two, one };

constexpr int donor(Mode mode, int qo) {
    if (mode == Mode::full_8l) return qo;
    return mode == Mode::two && qo < 4 ? 3 : 7;
}

struct Capacity {
    uint64_t adapter_bytes, slot_hot_cap, hot_tokens_cap;
    double reclaim_mib;
};

// B=4 reserves four consumer windows. The solo plan reserves only one.
constexpr Capacity plan(Mode mode) {
    constexpr uint64_t budget = 343932928, row = 256 + 72;
    const uint64_t donors = mode == Mode::one ? 1 : mode == Mode::two ? 2 : 8;
    const uint64_t matrices = (8 - donors) * 2 * 256 * 256 * sizeof(uint16_t);
    const uint64_t local = (8 - donors) * (1024 + 2 * 2048) * row;
    const uint64_t stride = donors * row;
    const uint64_t solo = budget - matrices - local;
    return {matrices, (solo - 3 * local) / (4 * stride), solo / stride,
            (solo - 131072 * stride) / 1048576.0};
}

inline constexpr uint32_t key = 0x4B455931u, value = 0x56414C31u;

constexpr uint8_t eden_rademacher_byte(uint32_t layer, uint32_t role, int lane,
                                       uint64_t seed = 0x4544454E5F4B5631ULL) {
    if (lane < 0 || lane >= 32) return 0;
    uint64_t z = seed ^ (layer * 0xD1B54A32D192ED03ULL) ^ (role * 0x94D049BB133111EBULL);
    z += (1 + lane / 8) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<uint8_t>((z ^ (z >> 31)) >> (8 * (lane % 8)));
}

using Head = std::array<float, 256>;

// CPU reference for raw rotated rows. K4V2 MQA already unrotates its output.
inline void eden_unrotate(Head& x, uint32_t layer, uint32_t role) {
    for (int h = 1; h < 256; h *= 2)
        for (int base = 0; base < 256; base += 2 * h)
            for (int i = base; i < base + h; ++i) {
                float a = x[i], b = x[i + h];
                x[i] = a + b;
                x[i + h] = a - b;
            }
    for (int lane = 0; lane < 32; ++lane) {
        const auto signs = eden_rademacher_byte(layer, role, lane);
        for (int j = 0; j < 8; ++j)
            x[8 * lane + j] *= (signs & (1 << j)) ? 0.0625f : -0.0625f;
    }
}

struct DualSubspaceAdapter {
    std::vector<uint16_t> m_k, m_v;
    std::vector<uint16_t> m_idx;             // v2 only: 128x128 indexer projection
    float alpha_logit = 0.f;                 // ChunkBlendGate; no role in the v2 two-way causal split
    std::array<float, 16> far_lse_bias{};    // per query head, added to the donor LSE before the merge

    // Row-vector CPU reference. Inputs and outputs are in the unrotated basis.
    Head project_query(const Head& q) const { return project(q, m_k, true); }
    Head project_output(const Head& o) const { return project(o, m_v, false); }

private:
    static Head project(const Head& x, const std::vector<uint16_t>& m, bool transpose) {
        if (m.size() != 256 * 256) throw std::logic_error("LastKV: no consumer matrix");
        Head y{};
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j) {
                const auto bits = m[transpose ? j * 256 + i : i * 256 + j];
                y[j] += x[i] * std::bit_cast<float>(uint32_t(bits) << 16);
            }
        return y;
    }
};

struct Adapter {
    Mode mode;
    std::array<DualSubspaceAdapter, 8> layers;
    int contract_version = 1;     // 1 = lastkv_nope_dsa_v1, 2 = lastkv_nope_dsa_v2 (adds m_idx)
    bool step0_identity = true;   // false = trained v2 adapter inside the certified envelope
};

// Trained-adapter envelope of the v2 contract: every entry finite, ||M - I||_F <= sqrt(dim) and
// ||M - I||_2 <= 1 (tolerance 1e-9 as in the reference validator). The spectral bound is decided
// without an SVD: ||R||_2 <= c iff c^2 I - R^T R is positive semidefinite (Cholesky).
inline bool trained_matrix_ok(const std::vector<uint16_t>& m, int dim) {
    const size_t n = size_t(dim);
    if (m.size() != n * n) return false;
    std::vector<double> r(n * n), g(n * n, 0.0);
    double fro2 = 0;
    for (size_t i = 0; i < m.size(); ++i) {
        const float v = std::bit_cast<float>(uint32_t(m[i]) << 16);
        if (!std::isfinite(v)) return false;
        r[i] = double(v) - (i % (n + 1) == 0 ? 1.0 : 0.0);
        fro2 += r[i] * r[i];
    }
    if (!(std::sqrt(fro2) <= std::sqrt(double(dim)) + 1e-9)) return false;
    for (size_t k = 0; k < n; ++k)
        for (size_t i = 0; i < n; ++i) {
            const double a = r[k * n + i];
            if (a == 0.0) continue;
            for (size_t j = 0; j <= i; ++j) g[i * n + j] -= a * r[k * n + j];
        }
    for (size_t i = 0; i < n; ++i) g[i * n + i] += (1.0 + 1e-9) * (1.0 + 1e-9);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j) {
            double v = g[i * n + j];
            for (size_t k = 0; k < j; ++k) v -= g[i * n + k] * g[j * n + k];
            if (i == j) {
                if (!(v > 0.0)) return false;
                g[i * n + i] = std::sqrt(v);
            } else {
                g[i * n + j] = v / g[j * n + j];
            }
        }
    return true;
}

inline nlohmann::json health(const Adapter* a) {
    const auto mode = a ? a->mode : Mode::full_8l;
    const auto p = plan(mode);
    auto donors = nlohmann::json::array();
    for (int q = 0; q < 8; ++q)
        if (donor(mode, q) == q) donors.push_back(q);
    return {{"enabled", a != nullptr}, {"device_active", false}, {"plan_only", true},
            {"mode", !a ? "full_8l" : mode == Mode::two ? "8to2l" : "8to1l"},
            {"donor_layers", donors}, {"adapter_bytes", p.adapter_bytes},
            {"slot_hot_cap", p.slot_hot_cap}, {"hot_tokens_cap", p.hot_tokens_cap},
            {"reclaim_mib", p.reclaim_mib}};
}

// Accepts the certified v1 step-0 layout and the v2 layout (v1 + m_idx). step0_identity="true"
// validates every payload bit, including the zero FP32 controls. step0_identity="false" exists only
// in v2 and requires finite controls and matrices inside the trained envelope.
inline std::unique_ptr<Adapter> load(const char* path) {
    if (!path || !*path) return {};
    static_assert(std::endian::native == std::endian::little);
    using Json = nlohmann::json;
    std::ifstream in(path, std::ios::binary);
    auto require = [](bool ok, const char* reason) {
        if (!ok) throw std::runtime_error(std::string("LastKV: ") + reason);
    };
    require(in.is_open(), "cannot open adapter");
    auto read = [&](void* dest, size_t bytes) {
        require(bool(in.read(static_cast<char*>(dest), bytes)), "truncated adapter");
    };
    uint64_t len;
    read(&len, sizeof(len));
    require(len > 0 && len <= 16384, "invalid header length");
    std::string header(len, ' ');
    read(header.data(), len);
    require(header.front() == '{' && header.find('\0') == std::string::npos, "invalid JSON header");
    size_t keys = 0;
    const auto root = Json::parse(header, [&](int depth, Json::parse_event_t event, Json&) {
        require(depth <= 4, "nested header");
        if (event == Json::parse_event_t::key) ++keys;
        return true;
    });
    const auto& meta = root.at("__metadata__");
    const bool two = meta.at("mode") == "8to2l";
    auto a = std::make_unique<Adapter>();
    a->mode = two ? Mode::two : Mode::one;
    const bool v2 = meta.at("schema_version") == "lastkv_nope_dsa_v2";
    a->contract_version = v2 ? 2 : 1;
    a->step0_identity = !(v2 && meta.at("step0_identity") == "false");
    const bool step0 = a->step0_identity;
    Json expected = {{"mode", two ? "8to2l" : "8to1l"}, {"step0_identity", step0 ? "true" : "false"},
        {"schema_version", v2 ? "lastkv_nope_dsa_v2" : "lastkv_nope_dsa_v1"}, {"exl3_mul1_locked", "true"},
        {"head_dim", "256"}, {"h_q", "16"}, {"h_kv", "1"}, {"qk_rope_head_dim", "0"},
        {"sink_tokens", "1024"}, {"chunk_size", "2048"}, {"donor_qos", two ? "3,7" : "7"},
        {"consumer_qos", two ? "0,1,2,4,5,6" : "0,1,2,3,4,5,6"}};
    if (v2) {
        expected["idx_dim"] = "128";
        expected["s_recent"] = "5120";
        expected["contract"] = "nemochonk_lastkv_v2_contract.hpp";
    }
    require(meta == expected, "metadata mismatch");
    const size_t tensors = (two ? 6 : 7) * (v2 ? 5 : 4);
    require(root.size() == tensors + 1 && keys == 1 + expected.size() + 4 * tensors,
            "missing, duplicate or extra keys");

    size_t offset = 0;
    auto tensor = [&](const std::string& name, const char* dtype, Json shape, void* data, size_t bytes) {
        const Json spec = {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {offset, offset + bytes}}};
        // Serialized comparison distinguishes floating point offsets from integers.
        require(root.at(name).dump() == spec.dump(), "tensor layout mismatch");
        read(data, bytes);
        offset += bytes;
    };
    // Safetensors stores all F32 controls before the BF16 matrix pairs.
    for (bool matrices : {false, true}) {
        for (int q = 0; q < 8; ++q) {
            const int d = donor(a->mode, q);
            if (q == d) continue;
            const auto prefix = "lastkv.consumer_qo" + std::to_string(q) + ".donor_qo" + std::to_string(d) + ".";
            if (!matrices) {
                std::array<float, 17> controls{};
                tensor(prefix + "alpha_logit", "F32", {1}, controls.data(), 4);
                tensor(prefix + "far_lse_bias", "F32", {16}, controls.data() + 1, 64);
                require(!v2 || controls[0] == 0.f, "v2 alpha_logit is reserved");
                for (auto v : controls)
                    require(step0 ? std::bit_cast<uint32_t>(v) == 0 : std::isfinite(v), "invalid control");
                a->layers[q].alpha_logit = controls[0];
                std::copy(controls.begin() + 1, controls.end(), a->layers[q].far_lse_bias.begin());
                continue;
            }
            auto matrix = [&](const char* name, std::vector<uint16_t>& m, int dim) {
                m.resize(size_t(dim) * size_t(dim));
                tensor(prefix + name, "BF16", {dim, dim}, m.data(), m.size() * sizeof(uint16_t));
                if (!step0) {
                    require(trained_matrix_ok(m, dim), "trained matrix non-finite or outside the envelope");
                    return;
                }
                for (size_t i = 0; i < m.size(); ++i)
                    require(m[i] == (i % size_t(dim + 1) == 0 ? 0x3f80 : 0), "invalid step-0 matrix");
            };
            if (v2) matrix("m_idx", a->layers[q].m_idx, 128);
            matrix("m_k", a->layers[q].m_k, 256);
            matrix("m_v", a->layers[q].m_v, 256);
        }
    }
    require(in.peek() == std::char_traits<char>::eof() && !in.bad(), "trailing data or read failure");
    return a;
}

} // namespace hf::nemochonk::lastkv
