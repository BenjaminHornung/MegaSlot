#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstddef>
#if defined(NEFON_V4_SPEED_KERNEL_TU)
#include <cuda_runtime.h>
#else
#include <cstdlib>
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

// Wave-60B: calibrated Stage-1.5 PostHocHaltHead layout (exact FP32, no RMSNorm).
// Matches trueloop_v4_nested.py PostHocHaltHead: Linear(3072, 128) -> SiLU -> Linear(128, 1) -> Sigmoid.
inline constexpr int halt_dim = 3072, halt_hidden = 128;
inline constexpr int halt_b0 = halt_hidden * halt_dim;
inline constexpr int halt_w2 = halt_b0 + halt_hidden;
inline constexpr int halt_b2 = halt_w2 + halt_hidden;
inline constexpr int halt_size = halt_b2 + 1;
inline constexpr size_t halt_bytes = size_t(halt_size) * sizeof(float);
static_assert(halt_size == 393473 && halt_bytes == 1573892);

// Wave-106 Track-10 (NEFON_V4_BRIDGES_MULTICTA=1): multi-CTA split geometry & scratch layout.
//   - LC-DMoE + RMSNorm + WHT-128:
//       s1: dim3(20, M), 128T (4 warps/CTA -> 80 hidden units exact; 80 CTAs @ M=4 = 83.3% XTX CU fill)
//       s2: dim3(12, M),  64T (2 warps/CTA -> 768 cols exact;     48 CTAs @ M=4 = 50.0% XTX CU fill)
//   - CD-DAB:
//       s1: dim3(16, M), 128T (4 warps/CTA -> 64 rank units exact; 16 CTAs @ M=1, 64 CTAs @ M=4 = 66.7% CU fill)
//       s2: dim3(24, M), 128T (128 cols/CTA -> 3072 cols exact;    24 CTAs @ M=1, 96 CTAs @ M=4 = 100.0% CU fill)
inline constexpr int lc_mcta_s1_threads = 128;
inline constexpr int lc_mcta_s1_waves = lc_mcta_s1_threads / 32;
inline constexpr int lc_mcta_s1_ctas_per_row = 80 / lc_mcta_s1_waves;
inline constexpr int lc_mcta_s2_threads = 64;
inline constexpr int lc_mcta_s2_waves = lc_mcta_s2_threads / 32;
inline constexpr int lc_mcta_s2_cols_per_cta = lc_mcta_s2_threads;
inline constexpr int lc_mcta_s2_ctas_per_row = 768 / lc_mcta_s2_cols_per_cta;
inline constexpr int cd_mcta_s1_threads = 128;
inline constexpr int cd_mcta_s1_waves = cd_mcta_s1_threads / 32;
inline constexpr int cd_mcta_s1_ctas_per_row = 64 / cd_mcta_s1_waves;
inline constexpr int cd_mcta_s2_threads = 128;
inline constexpr int cd_mcta_s2_ctas_per_row = 3072 / cd_mcta_s2_threads;
static_assert(lc_mcta_s1_ctas_per_row == 20 && lc_mcta_s1_ctas_per_row * lc_mcta_s1_waves == 80);
static_assert(lc_mcta_s2_ctas_per_row == 12 && lc_mcta_s2_ctas_per_row * lc_mcta_s2_cols_per_cta == 768);
static_assert(cd_mcta_s1_ctas_per_row == 16 && cd_mcta_s1_ctas_per_row * cd_mcta_s1_waves == 64);
static_assert(cd_mcta_s2_ctas_per_row == 24 && cd_mcta_s2_ctas_per_row * cd_mcta_s2_threads == 3072);

struct LcMctaScratchLayout {
    size_t off_mid = 0;
    size_t off_y = 0;
    size_t off_sq = 0;
    size_t off_done = 0;
    size_t total_bytes = 0;
};

constexpr LcMctaScratchLayout compute_lc_mcta_scratch_layout(int max_rows) noexcept {
    auto al256 = [](size_t n) constexpr noexcept -> size_t {
        return (n + 255ULL) & ~255ULL;
    };
    const size_t mr = static_cast<size_t>(max_rows > 0 ? max_rows : 1);
    LcMctaScratchLayout lay{};
    lay.off_mid = 0ULL;
    lay.off_y = al256(lay.off_mid + mr * 80ULL * sizeof(float));
    lay.off_sq = al256(lay.off_y + mr * 768ULL * sizeof(float));
    lay.off_done = al256(lay.off_sq + mr * static_cast<size_t>(lc_mcta_s2_ctas_per_row) * sizeof(float));
    lay.total_bytes = al256(lay.off_done + mr * sizeof(int32_t));
    return lay;
}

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
V4S_HD inline float lc_silu(float x) {
    return x / (1.f + expf(-x));
}
// Opus #18 M-invariant gate scalar packer: zeros batch-cut-dependent entropy scalars [0..2]
// and writes only the request-level effort scalar into [3].
V4S_HD inline void pack_m_invariant_gate_scalars(float effort_scalar, float out[4]) noexcept {
    if (!out) return;
    out[0] = 0.f;
    out[1] = 0.f;
    out[2] = 0.f;
    const bool finite_s =
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        isfinite(effort_scalar);
#else
        std::isfinite(effort_scalar);
#endif
    const float s = finite_s ? effort_scalar : 0.50f;
    out[3] = s < 0.f ? 0.f : (s > 1.f ? 1.f : s);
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
                   const float* r2, const float* keep, float* out, bool use_silu = false) {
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
    for (int i = 0; i < 80; i++) {
        const float pre = dot(w + dz + i * 768, x, 768) + dot(w + z2w + i * 768, x + 768, 768) +
                          dot(w + rw + i * 512, x + 1536, 512);
        mid[i] = use_silu ? lc_silu(pre) : clamped_relu2_limit(pre);
    }
    for (int i = 0; i < 768; i++) {
        float a = fp32(w[alpha + i]);
        out[i] = a == 0 ? keep[i] : keep[i] + a * dot(w + up + i * 80, mid, 80);
    }
}
inline void lc_batch_cpu(const uint16_t* w, int m, int pair, const uint8_t* mask,
                         const float* z1, const float* z2, const float* r1, const float* r2,
                         const float* keep, float* out, bool use_silu = false) {
    if (!w || !keep || !out || m <= 0 || unsigned(pair) >= 8u) return;
    for (int row = 0; row < m; ++row) {
        const size_t z_off = size_t(row) * 768u;
        const size_t r_off = size_t(row) * 512u;
        if (mask && mask[row] == 0u) {
            std::copy_n(keep + z_off, 768u, out + z_off);
        } else {
            lc_cpu(w, pair, z1 + z_off, z2 + z_off, r1 + r_off, r2 + r_off,
                   keep + z_off, out + z_off, use_silu);
        }
    }
}
inline void depth_contrastive_cpu(const float* z_base, const float* z_deep, float* z_out,
                                  int m, int width, float gamma, const uint8_t* mask = nullptr) noexcept {
    if (!z_base || !z_deep || !z_out || m <= 0 || width <= 0) return;
    for (int row = 0; row < m; ++row) {
        const bool active = (gamma != 0.f) && (!mask || mask[row] != 0u);
        const size_t off = size_t(row) * size_t(width);
        for (int i = 0; i < width; ++i) {
            const float d = z_deep[off + i];
            z_out[off + i] = active ? std::fma(gamma, d - z_base[off + i], d) : d;
        }
    }
}
// CD-DAB CPU reference. Supports base=nullptr (inline 2x1 mode: aligns v4 directly).
// Inactive rows (mask[row]==0) copy base (or v4 when base==nullptr) without dereferencing nullptr.
inline void cd_cpu(const uint16_t* w, const float* base, const float* v4, float* out) {
    float x[3072], mid[64];
    for (int i = 0; i < 3072; i++)
        x[i] = base ? (v4[i] - base[i]) : v4[i];
    normalize(x, 3072);
    for (int i = 0; i < 64; i++)
        mid[i] = v4_nested::detail::silu_f32(dot(w + i * 3072, x, 3072));
    for (int i = 0; i < 3072; i++) {
        const float src = base ? base[i] : v4[i];
        const float diff = base ? (v4[i] - base[i]) : v4[i];
        float d = fp32(w[gamma_cd + i]) * dot(w + cd_b + i * 64, mid, 64) +
                  fp32(w[beta_cd + i]) * diff;
        out[i] = d == 0.f ? src : src + d;
    }
}
inline void cd_batch_cpu(const uint16_t* w, int m, const uint8_t* mask,
                         const float* base, const float* v4, float* out) {
    if (!w || !v4 || !out || m <= 0) return;
    for (int row = 0; row < m; ++row) {
        const size_t off = size_t(row) * 3072u;
        const float* b_row = base ? (base + off) : nullptr;
        const float* v_row = v4 + off;
        float* o_row = out + off;
        if (mask && mask[row] == 0u) {
            const float* src = b_row ? b_row : v_row;
            std::copy_n(src, 3072u, o_row);
        } else {
            cd_cpu(w, b_row, v_row, o_row);
        }
    }
}
inline void dh_cpu(const uint16_t* w, const float* mtp, float* logits) {
    float mid[16];
    for (int i = 0; i < 16; i++)
        mid[i] = dot(w + cd_v + i * 3072, mtp, 3072);
    for (int i = 0; i < 16384; i++)
        logits[i] = dot(w + cd_u + i * 16, mid, 16);
}

// Loads and validates the Stage-1.5 calibrated adapter.halt_head.net.* tensors as packed FP32.
inline bool load_step200_halt_head(std::FILE* file, std::vector<float>& weights,
                                   float* out_calibrated_tau = nullptr, std::string* err = nullptr) {
    namespace io = hf::nemochonk::v4_nested::detail;
    weights.clear();
    if (out_calibrated_tau) *out_calibrated_tau = 1.0f;
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    io::AdapterIndex idx;
    if (!io::read_index(file, idx, nullptr, err)) return false;
    const auto sit = idx.meta_kv.find("schema_version");
    if (sit == idx.meta_kv.end() ||
        (sit->second != "trueloop_v4_nested_v1" && sit->second != "trueloop_v4_stage15_halt_v1")) {
        return fail("halt head schema mismatch");
    }
    hf::nemochonk::v4_nested::HaltHeadHost head;
    if (!io::read_halt_head(file, idx, head, err)) return false;
    if (head.w0.size() != size_t(halt_hidden) * size_t(halt_dim) ||
        head.b0.size() != size_t(halt_hidden) ||
        head.w2.size() != size_t(halt_hidden) ||
        head.b2.size() != 1u) {
        return fail("missing or malformed adapter.halt_head tensors");
    }
    std::vector<float> packed;
    packed.reserve(halt_size);
    packed.insert(packed.end(), head.w0.begin(), head.w0.end());
    packed.insert(packed.end(), head.b0.begin(), head.b0.end());
    packed.insert(packed.end(), head.w2.begin(), head.w2.end());
    packed.insert(packed.end(), head.b2.begin(), head.b2.end());
    for (float v : packed) {
        if (!std::isfinite(v)) return fail("non-finite weight in adapter.halt_head");
    }
    if (out_calibrated_tau) {
        const auto tit = idx.meta_kv.find("halt_threshold");
        if (tit != idx.meta_kv.end() && !tit->second.empty()) {
            char* end = nullptr;
            const float tv = std::strtof(tit->second.c_str(), &end);
            if (end != tit->second.c_str() && *end == '\0' && std::isfinite(tv) &&
                tv >= 0.0f && tv <= 1.0f) {
                *out_calibrated_tau = tv;
            }
        }
    }
    weights.swap(packed);
    return true;
}

inline float halt_head_prob_cpu(const float* halt_w, const float* h) {
    float mid[halt_hidden];
    for (int i = 0; i < halt_hidden; ++i) {
        const float* row = halt_w + size_t(i) * size_t(halt_dim);
        float sum = halt_w[halt_b0 + i];
        for (int j = 0; j < halt_dim; ++j) sum += row[j] * h[j];
        mid[i] = v4_nested::detail::silu_f32(sum);
    }
    float y = halt_w[halt_b2];
    for (int i = 0; i < halt_hidden; ++i) y += halt_w[halt_w2 + i] * mid[i];
    return v4_nested::detail::sigmoid_f32(y);
}

// Polarity matches v4_speed_bridges.py DV4PrefixGate:
//   easy token (prob >= tau) -> 0 (skip m=2)
//   hard token (prob <  tau) -> 1 (run  m=2), fail-open on NaN.
inline uint8_t halt_gate_cpu(const float* halt_w, const float* h, float tau,
                             float* out_prob = nullptr) {
    const float p = halt_head_prob_cpu(halt_w, h);
    if (out_prob) *out_prob = p;
    return !(p >= tau) ? 1u : 0u;
}

inline int halt_gate_batch_cpu(const float* halt_w, int m, const float* h, float tau,
                               uint8_t* mask, float* out_prob = nullptr) {
    if (!halt_w || !h || !mask || m <= 0) return 0;
    int any_active = 0;
    for (int row = 0; row < m; ++row) {
        const uint8_t a = halt_gate_cpu(
            halt_w, h + size_t(row) * size_t(halt_dim), tau,
            out_prob ? (out_prob + row) : nullptr);
        mask[row] = a;
        any_active |= int(a);
    }
    return any_active;
}

#endif // host loader and references
#if defined(__HIPCC__) || defined(__CUDACC__) || defined(NEFON_USE_HIP)
// Device API always takes the full blob. All inputs row-major FP32 except H_keep (FP16 bits).
// scalars=nullptr selects h1-only. Active mask is one byte per token. Ghost outputs must be disjoint.
void launch_gate(const uint16_t* blob, int m, const float* h, const float* scalars, float tau, uint8_t* mask,
                 cudaStream_t stream);
// Additive masked gate with warp-0 instant early exit when in_mask[row]==0 and optional d_any_active flag.
void launch_gate_masked(const uint16_t* blob, int m, const float* h, const float* scalars, float tau,
                        const uint8_t* in_mask, uint8_t* out_mask, int* d_any_active, cudaStream_t stream);
// Wave-60B calibrated Stage-1.5 PostHocHaltHead gate (graph-capturable).
// Emits mask[row]=0 (easy: skip m=2) when sigmoid(logit) >= tau, mask[row]=1 (hard: run m=2) otherwise,
// plus optional d_any_active (0 iff all rows skip) and optional d_prob_out[m].
void launch_v4_step200_halt_gate(const float* halt_w, int m, const float* h, float tau,
                                 uint8_t* mask, int* d_any_active, float* d_prob_out, cudaStream_t stream);
// Self-contained for active and inactive rows: inactive rows (mask[row]==0) unpack
// keep[row*768..+768) (FP16 -> FP32) directly into out without touching z1/z2/r1/r2.
void launch_lc(const uint16_t* blob, int m, int pair, const uint8_t* mask, const float* z1, const float* z2,
               const float* r1, const float* r2, const uint16_t* keep, float* out, cudaStream_t stream,
               bool use_silu = false);
// Lightweight depth-contrastive extrapolation:
//   z_out = z_deep + gamma * (z_deep - z_base) for active rows (mask==nullptr or mask[row]!=0).
//   gamma == 0.0f or inactive rows copy z_deep verbatim (safe when z_out == z_deep).
void launch_depth_contrastive_f32(const float* z_base, const float* z_deep, float* z_out,
                                  int m, int width, float gamma, const uint8_t* mask,
                                  cudaStream_t stream);
// base=nullptr selects inline 2x1 mode (aligns v4 directly; inactive rows copy v4).
// Optional scratch_mid (at least m * 64 floats, disjoint from out/mask) enables 2-stage multi-CTA dispatch.
void launch_cd(const uint16_t* blob, int m, const uint8_t* mask, const float* base, const float* v4,
               float* out, cudaStream_t stream, float* scratch_mid = nullptr);
// Optional scratch_mid (at least m * 16 floats, disjoint from delta/mask) enables 2-stage multi-CTA dispatch.
void launch_dh(const uint16_t* blob, int m, const uint8_t* mask, const float* mtp, float* delta,
               cudaStream_t stream, float* scratch_mid = nullptr);
#endif
} // namespace hf::nemochonk::v4_speed
