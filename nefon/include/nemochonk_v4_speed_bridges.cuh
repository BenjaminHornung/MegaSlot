#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstddef>
#if defined(NEFON_V4_SPEED_KERNEL_TU)
#include <cuda_runtime.h>
#else
#include "nemochonk_v4_nested_adapter.cuh"
#endif

namespace hf::nemochonk::v4_speed {
enum class Kind { Gate, LC, CD };
enum class Row { Commit, Ghost };
inline constexpr int max_novel_experts = 0;
inline constexpr int gate_bias = 64 * 3076, gate_out = gate_bias + 64, gate_size = gate_out + 66;
inline constexpr int dz = 2048, z2w = dz + 80 * 768, rw = z2w + 80 * 768;
inline constexpr int up = rw + 80 * 512, alpha = up + 768 * 80, pair_size = alpha + 768;
inline constexpr int cd_b = 3072 * 64, gamma_cd = cd_b * 2, beta_cd = gamma_cd + 3072;
inline constexpr int cd_v = beta_cd + 3072, cd_u = cd_v + 16 * 3072, cd_size = cd_u + 16384 * 16;
inline constexpr int lc_offset = gate_size, cd_offset = lc_offset + 8 * pair_size;
inline constexpr size_t blob_bytes = (cd_offset + cd_size) * sizeof(uint16_t);
static_assert(gate_size == 196994 && pair_size == 228096 && cd_size == 710656);

#if defined(__HIPCC__) || defined(__CUDACC__)
#define V4S_HD __host__ __device__
#else
#define V4S_HD
#endif
V4S_HD constexpr bool writes_state(Row row) { return row == Row::Commit; }
V4S_HD constexpr float selected_logit(bool active, float base, float ghost) { return active ? ghost : base; }
V4S_HD inline float fp32(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }
V4S_HD inline float clamped_relu2_limit(float x, float limit = 7.f) {
    float a = fmaxf(0.f, limit * tanhf(x / limit));
    return a * a;
}
#undef V4S_HD

#ifndef NEFON_V4_SPEED_KERNEL_TU
inline uint16_t bf16(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// One checkpoint per schema. Only publish a complete, validated component.
inline bool load(std::FILE* file, Kind kind, std::vector<uint16_t>& blob, std::string* err = nullptr) {
    namespace io = hf::nemochonk::v4_nested::detail;
    blob.clear();
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    io::AdapterIndex idx;
    if (!io::read_index(file, idx, nullptr, err)) return false;
    const std::string prefix = kind == Kind::Gate ? "pre_block2_gate"
                               : kind == Kind::LC ? "lc_dmoe"
                                                  : "cd_dab";
    if (idx.meta_kv["schema_version"] != "v4_" + prefix + "_v1") return fail("bridge schema mismatch");
    std::unordered_map<std::string, std::string> cfg;
    if (idx.meta_kv.count("config_json") &&
        !io::parse_flat_json_object(idx.meta_kv.at("config_json"), cfg, err))
        return false;
    if (kind == Kind::LC && cfg.count("max_novel_experts") && cfg.at("max_novel_experts") != "0")
        return fail("LC requires max_novel_experts=0");
    if (kind == Kind::CD && cfg.count("enable_dh_delta") &&
        cfg.at("enable_dh_delta") != (idx.tensors.size() == 4 ? "false" : "true"))
        return fail("DH16 configuration mismatch");
    std::vector<uint16_t> result;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    std::vector<float> values;
    auto read = [&](std::string name, std::vector<uint64_t> shape) {
        const auto key = prefix + "." + name;
        if (!io::read_tensor_f32(file, idx.data_base, idx.payload_bytes, idx.tensors, key, shape, values,
                                 err))
            return false;
        const auto& entry = idx.tensors.at(key);
        ranges.emplace_back(entry.off_begin, entry.off_end);
        for (float f : values) {
            auto b = bf16(f);
            if (!std::isfinite(fp32(b))) return fail("BF16 overflow in " + key);
            result.push_back(b);
        }
        return true;
    };
    if (kind == Kind::Gate) {
        if (!read("fc1.weight", {64, 3076}) || !read("fc1.bias", {64}) || !read("fc2.weight", {1, 64}) ||
            !read("fc2.bias", {1}) || !read("slot_calib_bias", {1}))
            return false;
    } else if (kind == Kind::LC) {
        for (int i = 0; i < 8; i++) {
            const auto p = "blocks." + std::to_string(i) + ".";
            if (!read(p + "norm_dz.weight", {768}) || !read(p + "norm_z2.weight", {768}) ||
                !read(p + "norm_r.weight", {512}) || !read(p + "w_dz.weight", {80, 768}) ||
                !read(p + "w_z2.weight", {80, 768}) || !read(p + "w_r.weight", {80, 512}) ||
                !read(p + "w_out.weight", {768, 80}) || !read(p + "alpha", {768}))
                return false;
        }
    } else {
        if (!read("A_cd.weight", {64, 3072}) || !read("B_cd.weight", {3072, 64}) ||
            !read("gamma_cd", {3072}) || !read("beta_cd", {3072}))
            return false;
        if (idx.tensors.size() == 4)
            result.resize(cd_size, 0);
        else if (!read("V_cd.weight", {16, 3072}) || !read("U_cd.weight", {16384, 16}))
            return false;
    }
    if (ranges.size() != idx.tensors.size()) return fail("unexpected bridge tensor");
    std::sort(ranges.begin(), ranges.end());
    uint64_t end = 0;
    for (auto [a, b] : ranges) {
        if (a != end) return fail("overlap or hole in bridge payload");
        end = b;
    }
    if (end != idx.payload_bytes) return fail("trailing bridge payload");
    blob.swap(result);
    return true;
}

// Stage once before arena freeze. Copy blob_bytes from this vector into one arena allocation.
inline bool load_blob(FILE* gate, FILE* lc, FILE* cd, std::vector<uint16_t>& blob, std::string* err) {
    blob.clear();
    std::vector<uint16_t> all, part;
    all.reserve(blob_bytes / 2);
    for (auto [file, kind] : {std::pair{gate, Kind::Gate}, {lc, Kind::LC}, {cd, Kind::CD}}) {
        if (!load(file, kind, part, err)) return false;
        all.insert(all.end(), part.begin(), part.end());
    }
    blob.swap(all);
    return true;
}

inline float dot(const uint16_t* w, const float* x, int n) {
    float sum = 0;
    for (int i = 0; i < n; ++i)
        sum += fp32(w[i]) * x[i];
    return sum;
}
inline void normalize(float* x, int n, const uint16_t* scale = nullptr) {
    float sum = 0;
    for (int i = 0; i < n; ++i)
        sum += x[i] * x[i];
    float inv = 1.f / sqrtf(sum / n + 1e-6f);
    for (int i = 0; i < n; ++i)
        x[i] = x[i] * inv * (scale ? fp32(scale[i]) : 1.f);
}
inline bool gate_cpu(const uint16_t* w, const float* h, const float* scalars, float tau) {
    float x[3076]{};
    std::copy_n(h, 3072, x);
    normalize(x, 3072);
    if (scalars) std::copy_n(scalars, 4, x + 3072);
    float y = fp32(w[gate_out + 64]);
    for (int i = 0; i < 64; i++)
        y += fp32(w[gate_out + i]) *
             v4_nested::detail::silu_f32(dot(w + i * 3076, x, 3076) + fp32(w[gate_bias + i]));
    return v4_nested::detail::sigmoid_f32(y + fp32(w[gate_out + 65])) >= tau;
}
inline void lc_cpu(const uint16_t* w, int pair, const float* z1, const float* z2, const float* r1,
                   const float* r2, const float* keep, float* out) {
    w += pair * pair_size;
    float x[2048], mid[80];
    for (int i = 0; i < 768; i++) {
        x[i] = z2[i] - z1[i];
        x[768 + i] = z2[i];
    }
    for (int i = 0; i < 512; i++)
        x[1536 + i] = r2[i] - r1[i];
    normalize(x, 768, w);
    normalize(x + 768, 768, w + 768);
    normalize(x + 1536, 512, w + 1536);
    for (int i = 0; i < 80; i++)
        mid[i] = clamped_relu2_limit(dot(w + dz + i * 768, x, 768) + dot(w + z2w + i * 768, x + 768, 768) +
                                     dot(w + rw + i * 512, x + 1536, 512));
    for (int i = 0; i < 768; i++) {
        float a = fp32(w[alpha + i]);
        out[i] = a == 0 ? keep[i] : keep[i] + a * dot(w + up + i * 80, mid, 80);
    }
}
inline void cd_cpu(const uint16_t* w, const float* base, const float* v4, float* out) {
    float x[3072], mid[64];
    for (int i = 0; i < 3072; i++)
        x[i] = v4[i] - base[i];
    normalize(x, 3072);
    for (int i = 0; i < 64; i++)
        mid[i] = v4_nested::detail::silu_f32(dot(w + i * 3072, x, 3072));
    for (int i = 0; i < 3072; i++) {
        float d = fp32(w[gamma_cd + i]) * dot(w + cd_b + i * 64, mid, 64) +
                  fp32(w[beta_cd + i]) * (v4[i] - base[i]);
        out[i] = d == 0 ? base[i] : base[i] + d;
    }
}
inline void dh_cpu(const uint16_t* w, const float* mtp, float* logits) {
    float mid[16];
    for (int i = 0; i < 16; i++)
        mid[i] = dot(w + cd_v + i * 3072, mtp, 3072);
    for (int i = 0; i < 16384; i++)
        logits[i] = dot(w + cd_u + i * 16, mid, 16);
}

#endif // host loader and references
#if defined(__HIPCC__) || defined(__CUDACC__) || defined(NEFON_USE_HIP)
// Device API always takes the full blob. All inputs row-major FP32 except H_keep (FP16 bits).
// scalars=nullptr selects h1-only. Active mask is one byte per token. Ghost outputs must be disjoint.
void launch_gate(const uint16_t* blob, int m, const float* h, const float* scalars, float tau, uint8_t* mask,
                 cudaStream_t stream);
void launch_lc(const uint16_t* blob, int m, int pair, const uint8_t* mask, const float* z1, const float* z2,
               const float* r1, const float* r2, const uint16_t* keep, float* out, cudaStream_t stream);
void launch_cd(const uint16_t* blob, int m, const uint8_t* mask, const float* base, const float* v4,
               float* out, cudaStream_t stream);
void launch_dh(const uint16_t* blob, int m, const uint8_t* mask, const float* mtp, float* delta,
               cudaStream_t stream);
#endif
} // namespace hf::nemochonk::v4_speed
