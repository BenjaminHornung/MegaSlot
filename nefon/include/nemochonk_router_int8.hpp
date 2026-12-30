#pragma once

// ============================================================================
// Wave-89 T5 (Invention P): Router-PhantomFold Per-Row Symmetric INT8
// ============================================================================
// Header-only C++20 host library (stdlib + env_compat.hpp only, hipcc-safe,
// zero external dependencies) implementing Modell Wave-N4 Invention P:
//   - Scans/handles all 28 MoE router gates (`layers.<l>.gate.weight`
//     [512, 3072] BF16 = 84.00 MiB always-active VRAM).
//   - Phantom-column truncation (`|shortcut_moe_pre_norm.weight[j]| < tau`,
//     default tau = 0.01f, exact match to Wave-N4 Table 4A): eliminates the
//     kurtosis=40.8..1813.5 phantom columns carrying 67.7%-89.1% of raw ||W||_F^2
//     while contributing 0.000%-0.021% of router logits (+24..+28 dB INT8 SNR!).
//   - Exact Rank-1 Mean-Cone Split (Theorem T18):
//       W_mc = W_tr - 1 * g_bar^T,   z_e = <W_mc[e], x> + <g_bar, x>
//     Mandatory under sigmoid(z_e) + router_bias_e (zero-byte drop causes rank
//     reversal!). g_bar stored in FP16 = 6,144 B/layer (168 KiB across 28L).
//   - Per-row symmetric INT8 with FP64 least-squares refined F32 row_sc:
//       q[e, d] in [-127, 127], packed 4x int8 LE per uint32_t.
//   - Exact 28-layer VRAM accounting (E=512, H=3072):
//       BF16:      28 * 512 * 3072 * 2 = 88,080,384 B (84.0000 MiB)
//       INT8:      28 * 512 * 3072 * 1 = 44,040,192 B (42.0000 MiB)
//       row_sc:    28 * 512 * 4        =     57,344 B ( 0.0547 MiB)
//       mean_cone: 28 * 3072 * 2       =    172,032 B ( 0.1641 MiB)
//       Total:                           44,269,568 B (42.2188 MiB)
//       Saved:                           43,810,816 B (41.7813 MiB = +222 quanta!)
//
// Sidecar safetensors loader (NEFON_ROUTER_INT8_PATH):
//   Accepts per-layer keys (either `layers.<l>.gate.*` or `moe.<ord>.gate.*`):
//     - qweight (aliases: weight_int8, int8_weight): I8/U8 [E, H] or U32 [E, H/4]
//     - row_scale (aliases: row_sc, scale): F32/F16/BF16 [E]
//     - mean_cone (alias: g_bar, optional): F16/BF16/F32 [H]
//   Fail-closed: rejects mode="eff_fold_mc" (requires pre-gamma x_norm hook;
//   never silently multiplies d_sc_in_ by gamma^2!), NaN/Inf, overlaps,
//   duplicate layer specs, bad shapes, or out-of-bounds offsets.
// ============================================================================

#include "env_compat.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf::nemochonk::router_int8 {

// ----------------------------------------------------------------------------
// Opt-in Environment Gates (strictly default OFF)
// ----------------------------------------------------------------------------
inline constexpr const char* kEnvRouterPhantomFoldInt8 = "NEFON_ROUTER_PHANTOMFOLD_INT8";
inline constexpr const char* kEnvRouterInt8Path = "NEFON_ROUTER_INT8_PATH";
inline constexpr std::string_view kFormatTag = "nemochonk_router_phantomfold_int8_v1";
inline constexpr std::string_view kSchemaV1Tag = "router_phantomfold_int8_v1";

inline constexpr float kDefaultPhantomTau = 0.01f;
inline constexpr uint32_t kDefaultNumMoeLayers = 28u;
inline constexpr uint32_t kDefaultNumExperts = 512u;
inline constexpr uint32_t kDefaultHiddenDim = 3072u;
inline constexpr uint64_t kCoreV8QuantumBytes = 196608ULL;  // 128 * 3072 * 4 / 8

inline bool parse_router_int8_flag(const char* raw) noexcept {
    if (raw == nullptr) return false;
    char norm[16];
    size_t n = 0u;
    for (const char* p = raw; *p != '\0'; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (std::isspace(c)) continue;
        if (n >= sizeof(norm)) return false;
        norm[n++] = static_cast<char>(std::tolower(c));
    }
    const std::string_view s(norm, n);
    return s == "1" || s == "true" || s == "yes" || s == "on";
}

inline bool parse_router_int8_env() {
    return parse_router_int8_flag(hf::env::get(kEnvRouterPhantomFoldInt8));
}

// ----------------------------------------------------------------------------
// Portable IEEE-754 binary16 / BF16 <-> FP32 helpers (zero CUDA/HIP dep)
// ----------------------------------------------------------------------------
inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        int e = -14;
        uint32_t m = mant;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | (mant == 0u ? 0x7F800000u : (0x7FC00000u | (mant << 13))));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t exp_raw = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp_raw == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
    }
    const int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t rounded = (mant + half_lsb - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    const uint32_t round_bit = (mant >> 12) & 1u;
    const uint32_t lsb = (mant >> 13) & 1u;
    uint32_t h_mant = (mant >> 13) + (round_bit & (lsb | ((mant & 0x0FFFu) != 0u)));
    int32_t h_exp = exp;
    if (h_mant == 0x0400u) {
        h_mant = 0u;
        ++h_exp;
        if (h_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp) << 10) | h_mant);
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

// ----------------------------------------------------------------------------
// Exact Byte Accounting & Device Handle Descriptor
// ----------------------------------------------------------------------------
struct RouterInt8Footprint {
    uint32_t num_layers = 0u;
    uint32_t num_experts = 0u;
    uint32_t hidden_dim = 0u;
    uint64_t bf16_bytes = 0u;
    uint64_t int8_bytes = 0u;
    uint64_t row_sc_bytes = 0u;
    uint64_t mean_cone_bytes = 0u;
    uint64_t total_bytes = 0u;
    int64_t saved_bytes = 0;
    double saved_mib = 0.0;
    int64_t saved_quanta = 0;
};

inline RouterInt8Footprint compute_router_int8_footprint(
    uint32_t num_layers = kDefaultNumMoeLayers,
    uint32_t num_experts = kDefaultNumExperts,
    uint32_t hidden_dim = kDefaultHiddenDim,
    bool mean_cone_f16 = true) noexcept {
    RouterInt8Footprint fp{};
    fp.num_layers = num_layers;
    fp.num_experts = num_experts;
    fp.hidden_dim = hidden_dim;
    const uint64_t mat_elems = static_cast<uint64_t>(num_layers) * num_experts * hidden_dim;
    fp.bf16_bytes = mat_elems * 2ULL;
    fp.int8_bytes = mat_elems;
    fp.row_sc_bytes = static_cast<uint64_t>(num_layers) * num_experts * sizeof(float);
    fp.mean_cone_bytes = static_cast<uint64_t>(num_layers) * hidden_dim *
                         (mean_cone_f16 ? sizeof(uint16_t) : sizeof(float));
    fp.total_bytes = fp.int8_bytes + fp.row_sc_bytes + fp.mean_cone_bytes;
    fp.saved_bytes = static_cast<int64_t>(fp.bf16_bytes) - static_cast<int64_t>(fp.total_bytes);
    fp.saved_mib = static_cast<double>(fp.saved_bytes) / (1024.0 * 1024.0);
    fp.saved_quanta = fp.saved_bytes / static_cast<int64_t>(kCoreV8QuantumBytes);
    return fp;
}

// Device pointer view stored inside NemoChonkEngine::BlockWeights (0 B VRAM when OFF).
struct RouterInt8Weight {
    const uint32_t* q_packed = nullptr;      // [num_experts, dim / 4] packed 4x int8 LE
    const float* row_sc = nullptr;           // [num_experts] F32 per-row scale
    const uint16_t* mean_cone_f16 = nullptr; // [dim] F16 Rank-1 mean-cone g_bar (optional)
    const float* norm_w_div = nullptr;       // [dim] F32 non-owning shortcut_norm_w for eff_mc (0 B extra)
    int num_experts = 0;
    int dim = 0;
    uint8_t uses_x_norm = 0u;                // 1: eff_mc_int8 (divides x_sc by norm_w_div), 0: phtr_mc

    bool valid() const noexcept {
        return q_packed != nullptr && row_sc != nullptr &&
               num_experts > 0 && dim > 0 && (dim % 4) == 0 &&
               (uses_x_norm == 0u || norm_w_div != nullptr);
    }
};

// ----------------------------------------------------------------------------
// Quantized Layer Representation & Boot-Time PhTr+MC Quantizer
// ----------------------------------------------------------------------------
struct QuantizedRouterLayer {
    uint32_t num_experts = 0u;
    uint32_t hidden_dim = 0u;
    uint32_t phantom_cols_zeroed = 0u;
    uint8_t uses_x_norm = 0u;              // 1: eff_mc_int8 (reads pre-gamma x_norm), 0: phtr_mc
    bool has_mean_cone = false;
    std::vector<uint32_t> q_packed;        // [E * (H / 4)] packed 4x int8 LE
    std::vector<float> row_sc;             // [E] FP32 least-squares refined scale
    std::vector<uint16_t> mean_cone_f16;   // [H] FP16 bits (empty when !has_mean_cone)
    std::vector<float> mean_cone_f32;      // [H] host FP32 copy (empty when !has_mean_cone)
    double raw_energy = 0.0;
    double truncated_energy = 0.0;
    double centered_energy = 0.0;

    uint64_t device_bytes() const noexcept {
        return static_cast<uint64_t>(q_packed.size()) * sizeof(uint32_t) +
               static_cast<uint64_t>(row_sc.size()) * sizeof(float) +
               static_cast<uint64_t>(mean_cone_f16.size()) * sizeof(uint16_t);
    }
};

inline uint32_t pack_i8x4_u32(int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

inline int8_t unpack_i8_from_u32(uint32_t pk, uint32_t byte_idx) noexcept {
    return static_cast<int8_t>((pk >> (byte_idx * 8u)) & 0xFFu);
}

// Quantizes [E, H] router gate matrix using Router-PhantomFold (PhTr+MC):
//   1. Optionally zeroes phantom columns where |shortcut_norm_w[j]| < phantom_tau.
//   2. Optionally subtracts Rank-1 Mean-Cone g_bar = mean(W_tr, axis=0) in FP64
//      and records g_bar in FP16 (exact 6 KiB at H=3072) + FP32 host copy.
//   3. Quantizes each row to symmetric INT8 in [-127, 127] with FP64 LS row_sc.
inline bool quantize_router_phtr_mc_int8(
    const float* gate_f32,
    const float* shortcut_norm_w,  // optional [H]; nullptr disables phantom truncation
    uint32_t num_experts,
    uint32_t hidden_dim,
    QuantizedRouterLayer& out,
    float phantom_tau = kDefaultPhantomTau,
    bool apply_mean_cone = true,
    std::string* err = nullptr) {
    if (err != nullptr) err->clear();
    auto fail = [&](const std::string& msg) -> bool {
        if (err != nullptr) *err = msg;
        return false;
    };
    if (!gate_f32 || num_experts == 0u || hidden_dim == 0u || (hidden_dim % 4u) != 0u) {
        return fail("router_int8: invalid input dimensions (hidden_dim must be divisible by 4)");
    }
    if (!std::isfinite(phantom_tau) || phantom_tau < 0.0f) {
        return fail("router_int8: phantom_tau must be finite and >= 0");
    }

    const uint32_t E = num_experts;
    const uint32_t H = hidden_dim;
    const uint32_t words_per_row = H / 4u;
    std::vector<uint8_t> is_phantom(H, 0u);
    uint32_t ph_count = 0u;
    if (shortcut_norm_w != nullptr && phantom_tau > 0.0f) {
        for (uint32_t d = 0u; d < H; ++d) {
            const float g = shortcut_norm_w[d];
            if (!std::isfinite(g)) {
                return fail("router_int8: non-finite shortcut_norm_w at col " + std::to_string(d));
            }
            if (std::fabs(g) < phantom_tau) {
                is_phantom[d] = 1u;
                ++ph_count;
            }
        }
    }

    std::vector<double> work(static_cast<size_t>(E) * H, 0.0);
    std::vector<double> g_bar(H, 0.0);
    double raw_e = 0.0;
    double tr_e = 0.0;
    for (uint32_t e = 0u; e < E; ++e) {
        const float* src = gate_f32 + static_cast<size_t>(e) * H;
        double* dst = work.data() + static_cast<size_t>(e) * H;
        for (uint32_t d = 0u; d < H; ++d) {
            const float v = src[d];
            if (!std::isfinite(v)) {
                return fail("router_int8: non-finite gate weight at (" +
                            std::to_string(e) + ", " + std::to_string(d) + ")");
            }
            const double vd = static_cast<double>(v);
            raw_e += vd * vd;
            if (is_phantom[d] != 0u) {
                dst[d] = 0.0;
            } else {
                dst[d] = vd;
                tr_e += vd * vd;
                g_bar[d] += vd;
            }
        }
    }

    QuantizedRouterLayer res{};
    res.num_experts = E;
    res.hidden_dim = H;
    res.phantom_cols_zeroed = ph_count;
    res.raw_energy = raw_e;
    res.truncated_energy = tr_e;
    res.q_packed.assign(static_cast<size_t>(E) * words_per_row, 0u);
    res.row_sc.assign(E, 0.0f);

    if (apply_mean_cone) {
        const double inv_e = 1.0 / static_cast<double>(E);
        res.mean_cone_f32.resize(H);
        res.mean_cone_f16.resize(H);
        bool any_nonzero = false;
        for (uint32_t d = 0u; d < H; ++d) {
            g_bar[d] *= inv_e;
            const float gf = static_cast<float>(g_bar[d]);
            res.mean_cone_f32[d] = gf;
            res.mean_cone_f16[d] = f32_to_f16_bits(gf);
            if (gf != 0.0f) any_nonzero = true;
        }
        res.has_mean_cone = any_nonzero;
        if (!any_nonzero) {
            res.mean_cone_f32.clear();
            res.mean_cone_f16.clear();
        } else {
            for (uint32_t e = 0u; e < E; ++e) {
                double* row = work.data() + static_cast<size_t>(e) * H;
                for (uint32_t d = 0u; d < H; ++d) {
                    row[d] -= g_bar[d];
                }
            }
        }
    }

    double cen_e = 0.0;
    std::vector<int8_t> q_row(H, 0);
    for (uint32_t e = 0u; e < E; ++e) {
        const double* row = work.data() + static_cast<size_t>(e) * H;
        double amax = 0.0;
        for (uint32_t d = 0u; d < H; ++d) {
            const double v = row[d];
            cen_e += v * v;
            const double av = std::fabs(v);
            if (av > amax) amax = av;
        }
        uint32_t* pk_dst = res.q_packed.data() + static_cast<size_t>(e) * words_per_row;
        if (amax == 0.0) {
            std::fill(pk_dst, pk_dst + words_per_row, 0u);
            res.row_sc[e] = 0.0f;
            continue;
        }
        const double sc_init = amax / 127.0;
        double dot_wq = 0.0;
        double dot_qq = 0.0;
        for (uint32_t d = 0u; d < H; ++d) {
            double qd = std::nearbyint(row[d] / sc_init);
            qd = std::clamp(qd, -127.0, 127.0);
            const int8_t qi = static_cast<int8_t>(static_cast<int32_t>(qd));
            q_row[d] = qi;
            const double qf = static_cast<double>(qi);
            dot_wq += row[d] * qf;
            dot_qq += qf * qf;
        }
        res.row_sc[e] = (dot_qq > 0.0) ? static_cast<float>(dot_wq / dot_qq) : 0.0f;
        for (uint32_t w = 0u; w < words_per_row; ++w) {
            pk_dst[w] = pack_i8x4_u32(
                q_row[w * 4u + 0u], q_row[w * 4u + 1u], q_row[w * 4u + 2u], q_row[w * 4u + 3u]);
        }
    }
    res.centered_energy = cen_e;
    out = std::move(res);
    return true;
}

// ----------------------------------------------------------------------------
// Exact CPU Reference GEMV (matches gfx1100 kernel algebraically).
// When norm_w_div != nullptr (eff_mc_int8, uses_x_norm == 1), recovers pre-gamma
// x_norm[d] = x_in[d] / norm_w_div[d] in FP32 with fail-closed zero/NaN check.
// ----------------------------------------------------------------------------
inline bool eval_router_int8_gemv_cpu(
    const uint32_t* q_packed,
    const float* row_sc,
    const uint16_t* mean_cone_f16,  // optional [H]
    const float* x_in,              // [M, x_stride]
    float* y_out,                   // [M, y_stride]
    uint32_t E,
    uint32_t H,
    uint32_t M,
    uint32_t x_stride,
    uint32_t y_stride,
    const float* norm_w_div = nullptr) noexcept {
    if (!q_packed || !row_sc || !x_in || !y_out || E == 0u || H == 0u || M == 0u ||
        (H % 4u) != 0u || x_stride < H || y_stride < E) {
        return false;
    }
    if (norm_w_div != nullptr) {
        for (uint32_t d = 0u; d < H; ++d) {
            const float g = norm_w_div[d];
            if (!std::isfinite(g) || g == 0.0f) return false;
        }
    }
    const uint32_t wpr = H / 4u;
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = x_in + static_cast<size_t>(m) * x_stride;
        float* ym = y_out + static_cast<size_t>(m) * y_stride;
        auto x_at = [&](uint32_t d) noexcept -> double {
            const float rv = xm[d];
            return static_cast<double>(norm_w_div ? (rv / norm_w_div[d]) : rv);
        };
        double mc_shift = 0.0;
        if (mean_cone_f16 != nullptr) {
            for (uint32_t d = 0u; d < H; ++d) {
                mc_shift += static_cast<double>(f16_bits_to_f32(mean_cone_f16[d])) * x_at(d);
            }
        }
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t* row = q_packed + static_cast<size_t>(e) * wpr;
            double acc = 0.0;
            for (uint32_t w = 0u; w < wpr; ++w) {
                const uint32_t pk = row[w];
                const uint32_t d0 = w * 4u;
                acc += static_cast<double>(unpack_i8_from_u32(pk, 0u)) * x_at(d0 + 0u);
                acc += static_cast<double>(unpack_i8_from_u32(pk, 1u)) * x_at(d0 + 1u);
                acc += static_cast<double>(unpack_i8_from_u32(pk, 2u)) * x_at(d0 + 2u);
                acc += static_cast<double>(unpack_i8_from_u32(pk, 3u)) * x_at(d0 + 3u);
            }
            ym[e] = static_cast<float>(acc * static_cast<double>(row_sc[e]) + mc_shift);
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Fail-Closed Safetensors Sidecar Loader (NEFON_ROUTER_INT8_PATH)
// ----------------------------------------------------------------------------
struct RouterInt8Sidecar {
    std::string mode;
    std::map<int, QuantizedRouterLayer> by_layer_idx;   // `layers.<l>.gate.*`
    std::map<int, QuantizedRouterLayer> by_moe_ordinal; // `moe.<ord>.gate.*`

    const QuantizedRouterLayer* find(int layer_idx, int moe_ordinal) const noexcept {
        if (auto it = by_layer_idx.find(layer_idx); it != by_layer_idx.end()) {
            return &it->second;
        }
        if (auto it = by_moe_ordinal.find(moe_ordinal); it != by_moe_ordinal.end()) {
            return &it->second;
        }
        return nullptr;
    }

    size_t layer_count() const noexcept { return by_layer_idx.size() + by_moe_ordinal.size(); }
};

namespace detail {

inline constexpr uint64_t kMaxHeaderBytes = 64ULL << 20;

inline std::string ascii_lower(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return out;
}

inline uint64_t get_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline size_t dtype_elem_bytes(std::string_view dt) noexcept {
    if (dt == "I8" || dt == "U8") return 1u;
    if (dt == "F16" || dt == "BF16") return 2u;
    if (dt == "F32" || dt == "U32" || dt == "I32") return 4u;
    return 0u;
}

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0u;
    uint64_t end = 0u;
};

class StJsonReader {
public:
    explicit StJsonReader(std::string_view src) noexcept : s_(src) {}

    bool parse(std::vector<StEntry>& entries,
               std::map<std::string, std::string>& meta,
               std::string& err) {
        skip_ws();
        if (!consume('{')) { err = "router_int8 st: expected '{'"; return false; }
        skip_ws();
        if (peek() == '}') { err = "router_int8 st: empty header"; return false; }
        for (;;) {
            std::string key;
            if (!parse_str(key, err)) return false;
            skip_ws();
            if (!consume(':')) { err = "router_int8 st: expected ':'"; return false; }
            skip_ws();
            if (key == "__metadata__") {
                if (!parse_meta(meta, err)) return false;
            } else {
                StEntry e{};
                e.name = std::move(key);
                if (!parse_entry(e, err)) return false;
                entries.push_back(std::move(e));
            }
            skip_ws();
            if (consume(',')) { skip_ws(); continue; }
            if (consume('}')) break;
            err = "router_int8 st: expected ',' or '}'";
            return false;
        }
        skip_ws();
        if (pos_ != s_.size()) { err = "router_int8 st: trailing bytes in header"; return false; }
        return true;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }
    char peek() const noexcept { return (pos_ < s_.size()) ? s_[pos_] : '\0'; }
    bool consume(char c) noexcept {
        if (pos_ < s_.size() && s_[pos_] == c) { ++pos_; return true; }
        return false;
    }
    bool parse_str(std::string& out, std::string& err) {
        out.clear();
        if (!consume('"')) { err = "router_int8 st: expected '\"'"; return false; }
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) { err = "router_int8 st: control char in string"; return false; }
            if (c != '\\') { out.push_back(static_cast<char>(c)); continue; }
            if (pos_ >= s_.size()) { err = "router_int8 st: truncated escape"; return false; }
            const char esc = s_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos_ + 4u > s_.size()) { err = "router_int8 st: bad \\u escape"; return false; }
                    uint32_t cp = 0u;
                    for (size_t i = 0u; i < 4u; ++i) {
                        const char hc = s_[pos_ + i];
                        uint32_t d = 0u;
                        if (hc >= '0' && hc <= '9') d = static_cast<uint32_t>(hc - '0');
                        else if (hc >= 'a' && hc <= 'f') d = 10u + static_cast<uint32_t>(hc - 'a');
                        else if (hc >= 'A' && hc <= 'F') d = 10u + static_cast<uint32_t>(hc - 'A');
                        else { err = "router_int8 st: bad hex in \\u"; return false; }
                        cp = (cp << 4) | d;
                    }
                    pos_ += 4u;
                    if (cp <= 0x7Fu) out.push_back(static_cast<char>(cp));
                    else if (cp <= 0x7FFu) {
                        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default: err = "router_int8 st: invalid escape"; return false;
            }
        }
        err = "router_int8 st: unterminated string";
        return false;
    }
    bool parse_u64(uint64_t& out, std::string& err) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
            err = "router_int8 st: expected uint";
            return false;
        }
        if (s_[pos_] == '0' && pos_ + 1u < s_.size() && s_[pos_ + 1u] >= '0' && s_[pos_ + 1u] <= '9') {
            err = "router_int8 st: leading zero";
            return false;
        }
        uint64_t v = 0u;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            const uint64_t d = static_cast<uint64_t>(s_[pos_++] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) {
                err = "router_int8 st: uint overflow";
                return false;
            }
            v = v * 10u + d;
        }
        out = v;
        return true;
    }
    bool parse_u64_arr(std::vector<uint64_t>& out, std::string& err) {
        out.clear();
        if (!consume('[')) { err = "router_int8 st: expected '['"; return false; }
        skip_ws();
        if (consume(']')) return true;
        for (;;) {
            uint64_t v = 0u;
            if (!parse_u64(v, err)) return false;
            out.push_back(v);
            skip_ws();
            if (consume(',')) { skip_ws(); continue; }
            if (consume(']')) return true;
            err = "router_int8 st: expected ',' or ']'";
            return false;
        }
    }
    bool parse_meta(std::map<std::string, std::string>& meta, std::string& err) {
        if (!consume('{')) { err = "router_int8 st: expected '{' in __metadata__"; return false; }
        skip_ws();
        if (consume('}')) return true;
        for (;;) {
            std::string k, v;
            if (!parse_str(k, err)) return false;
            skip_ws();
            if (!consume(':')) { err = "router_int8 st: expected ':' in __metadata__"; return false; }
            skip_ws();
            if (!parse_str(v, err)) return false;
            meta[std::move(k)] = std::move(v);
            skip_ws();
            if (consume(',')) { skip_ws(); continue; }
            if (consume('}')) return true;
            err = "router_int8 st: expected ',' or '}' in __metadata__";
            return false;
        }
    }
    bool parse_entry(StEntry& e, std::string& err) {
        if (!consume('{')) { err = "router_int8 st: expected '{' for tensor"; return false; }
        bool gd = false, gs = false, go = false;
        for (;;) {
            skip_ws();
            std::string k;
            if (!parse_str(k, err)) return false;
            skip_ws();
            if (!consume(':')) { err = "router_int8 st: expected ':' in tensor"; return false; }
            skip_ws();
            if (k == "dtype") {
                if (gd || !parse_str(e.dtype, err)) { err = "router_int8 st: bad dtype"; return false; }
                gd = true;
            } else if (k == "shape") {
                if (gs || !parse_u64_arr(e.shape, err)) return false;
                gs = true;
            } else if (k == "data_offsets") {
                std::vector<uint64_t> offs;
                if (go || !parse_u64_arr(offs, err) || offs.size() != 2u) {
                    err = "router_int8 st: bad data_offsets";
                    return false;
                }
                e.begin = offs[0];
                e.end = offs[1];
                go = true;
            } else {
                err = "router_int8 st: unexpected tensor field '" + k + "'";
                return false;
            }
            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) break;
            err = "router_int8 st: expected ',' or '}' in tensor";
            return false;
        }
        if (!gd || !gs || !go) { err = "router_int8 st: missing tensor field"; return false; }
        return true;
    }

    std::string_view s_;
    size_t pos_ = 0u;
};

inline bool parse_layer_key(std::string_view name,
                            bool& is_moe_ord,
                            int& idx_out,
                            std::string_view& field_out) noexcept {
    std::string_view rest;
    if (name.rfind("layers.", 0) == 0) {
        is_moe_ord = false;
        rest = name.substr(7);
    } else if (name.rfind("moe.", 0) == 0) {
        is_moe_ord = true;
        rest = name.substr(4);
    } else {
        return false;
    }
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0u) return false;
    int idx = 0;
    for (size_t i = 0u; i < dot; ++i) {
        const char c = rest[i];
        if (c < '0' || c > '9') return false;
        if (idx > 100000) return false;
        idx = idx * 10 + (c - '0');
    }
    rest = rest.substr(dot + 1u);
    if (rest.rfind("gate.", 0) == 0) {
        rest = rest.substr(5);
    } else if (rest.rfind("feed_forward.gate.", 0) == 0) {
        rest = rest.substr(18);
    } else {
        return false;
    }
    idx_out = idx;
    field_out = rest;
    return true;
}

}  // namespace detail

inline bool load_router_int8_safetensors(const std::string& path,
                                         RouterInt8Sidecar& out,
                                         std::string* err = nullptr) {
    if (err != nullptr) err->clear();
    auto fail = [&](const std::string& msg) -> bool {
        if (err != nullptr) *err = msg;
        return false;
    };
    if (path.empty()) return fail("router_int8: empty sidecar path");

    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    if (!f) return fail("router_int8: cannot open sidecar '" + path + "'");
    f.seekg(0, std::ios::end);
    const std::streamoff fsize_off = f.tellg();
    if (fsize_off < 8) return fail("router_int8: file too small: '" + path + "'");
    const uint64_t fsize = static_cast<uint64_t>(fsize_off);
    f.seekg(0, std::ios::beg);
    uint8_t len_buf[8]{};
    f.read(reinterpret_cast<char*>(len_buf), 8);
    if (f.gcount() != 8) return fail("router_int8: failed reading header length");
    const uint64_t hdr_len = detail::get_u64_le(len_buf);
    if (hdr_len == 0u || hdr_len > detail::kMaxHeaderBytes || hdr_len > fsize - 8u) {
        return fail("router_int8: invalid safetensors header length");
    }
    std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
    f.read(hdr_json.data(), static_cast<std::streamsize>(hdr_len));
    if (f.gcount() != static_cast<std::streamsize>(hdr_len)) {
        return fail("router_int8: truncated safetensors header");
    }
    const uint64_t data_base = 8u + hdr_len;
    const uint64_t data_size = fsize - data_base;

    std::vector<detail::StEntry> entries;
    std::map<std::string, std::string> meta;
    std::string perr;
    detail::StJsonReader reader(hdr_json);
    if (!reader.parse(entries, meta, perr)) return fail(perr);

    if (auto it = meta.find("format"); it != meta.end() && !it->second.empty() &&
        it->second != kFormatTag && it->second != kSchemaV1Tag) {
        return fail("router_int8: unsupported format '" + it->second + "'");
    }
    if (auto it = meta.find("schema_version"); it != meta.end() && !it->second.empty() &&
        it->second != kSchemaV1Tag && it->second != kFormatTag) {
        return fail("router_int8: unsupported schema_version '" + it->second + "'");
    }
    std::string mode = "phtr_mc";
    if (auto it = meta.find("mode"); it != meta.end() && !it->second.empty()) {
        mode = detail::ascii_lower(it->second);
        if (mode == "eff_fold_mc" || mode == "eff_fold") {
            return fail(
                "router_int8: mode='" + it->second +
                "' requires explicit per-layer uses_x_norm (use adaptive_mc_int8 or phtr_mc)");
        }
        if (mode != "phtr_mc" && mode != "phtr_mc_int8" && mode != "int8_sym" &&
            mode != "adaptive_mc_int8") {
            return fail("router_int8: unsupported mode '" + it->second + "'");
        }
    }
    const bool is_adaptive = (mode == "adaptive_mc_int8");
    const bool require_mean_restore =
        (meta.count("emit_mean_restore") && detail::ascii_lower(meta["emit_mean_restore"]) == "true") ||
        (meta.count("mean_center") && detail::ascii_lower(meta["mean_center"]) == "true");

    // Validate bounds & non-overlapping ranges across all tensors.
    std::vector<const detail::StEntry*> sorted_entries;
    sorted_entries.reserve(entries.size());
    for (const auto& e : entries) {
        const size_t eb = detail::dtype_elem_bytes(e.dtype);
        if (eb == 0u) return fail("router_int8: unsupported dtype '" + e.dtype + "' for " + e.name);
        uint64_t elems = 1u;
        for (uint64_t d : e.shape) {
            if (!detail::checked_mul_u64(elems, d, elems)) {
                return fail("router_int8: element count overflow for " + e.name);
            }
        }
        uint64_t expected_bytes = 0u;
        if (!detail::checked_mul_u64(elems, eb, expected_bytes) ||
            e.begin > e.end || e.end > data_size || (e.end - e.begin) != expected_bytes) {
            return fail("router_int8: byte range mismatch for " + e.name);
        }
        sorted_entries.push_back(&e);
    }
    std::sort(sorted_entries.begin(), sorted_entries.end(),
              [](const detail::StEntry* a, const detail::StEntry* b) noexcept {
                  return a->begin < b->begin;
              });
    for (size_t i = 1u; i < sorted_entries.size(); ++i) {
        if (sorted_entries[i]->begin < sorted_entries[i - 1u]->end) {
            return fail("router_int8: overlapping tensor offsets");
        }
    }

    struct RawLayer {
        const detail::StEntry* qw = nullptr;
        const detail::StEntry* sc = nullptr;
        const detail::StEntry* mc = nullptr;
        const detail::StEntry* uxn = nullptr;
    };
    std::map<std::pair<bool, int>, RawLayer> grouped;
    for (const auto& e : entries) {
        bool is_ord = false;
        int idx = -1;
        std::string_view field;
        if (!detail::parse_layer_key(e.name, is_ord, idx, field)) {
            return fail("router_int8: unrecognized tensor key '" + e.name + "'");
        }
        RawLayer& rl = grouped[{is_ord, idx}];
        if (field == "qweight" || field == "weight_int8" || field == "int8_weight") {
            if (rl.qw != nullptr) return fail("router_int8: duplicate qweight for " + e.name);
            rl.qw = &e;
        } else if (field == "row_scale" || field == "row_sc" || field == "scale") {
            if (rl.sc != nullptr) return fail("router_int8: duplicate row_scale for " + e.name);
            rl.sc = &e;
        } else if (field == "mean_cone" || field == "g_bar" || field == "mean_col_fp16") {
            if (rl.mc != nullptr) return fail("router_int8: duplicate mean_cone for " + e.name);
            rl.mc = &e;
        } else if (field == "uses_x_norm") {
            if (rl.uxn != nullptr) return fail("router_int8: duplicate uses_x_norm for " + e.name);
            rl.uxn = &e;
        } else {
            return fail("router_int8: unrecognized gate tensor field '" + std::string(field) + "'");
        }
    }
    if (grouped.empty()) return fail("router_int8: no router layers found in '" + path + "'");

    auto read_tensor_bytes = [&](const detail::StEntry& e, std::vector<uint8_t>& buf) -> bool {
        const size_t n = static_cast<size_t>(e.end - e.begin);
        buf.resize(n);
        if (n == 0u) return true;
        f.seekg(static_cast<std::streamoff>(data_base + e.begin), std::ios::beg);
        if (!f) return fail("router_int8: seek failed for " + e.name);
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
        if (f.gcount() != static_cast<std::streamsize>(n)) {
            return fail("router_int8: short read for " + e.name);
        }
        return true;
    };

    RouterInt8Sidecar tmp{};
    tmp.mode = std::move(mode);
    std::vector<uint8_t> raw;

    for (const auto& [key, rl] : grouped) {
        if (!rl.qw || !rl.sc) {
            return fail("router_int8: layer missing qweight or row_scale (idx=" +
                        std::to_string(key.second) + ")");
        }
        if (rl.qw->shape.size() != 2u || rl.sc->shape.size() != 1u) {
            return fail("router_int8: invalid tensor rank for layer idx=" +
                        std::to_string(key.second));
        }
        const uint64_t E64 = rl.qw->shape[0];
        uint64_t H64 = 0u;
        bool qw_is_u32 = false;
        if (rl.qw->dtype == "I8" || rl.qw->dtype == "U8") {
            H64 = rl.qw->shape[1];
        } else if (rl.qw->dtype == "U32") {
            if (!detail::checked_mul_u64(rl.qw->shape[1], 4u, H64)) {
                return fail("router_int8: hidden_dim overflow");
            }
            qw_is_u32 = true;
        } else {
            return fail("router_int8: qweight must be I8, U8, or U32 (got " + rl.qw->dtype + ")");
        }
        if (E64 == 0u || H64 == 0u || (H64 % 4u) != 0u ||
            E64 > std::numeric_limits<uint32_t>::max() ||
            H64 > std::numeric_limits<uint32_t>::max() ||
            rl.sc->shape[0] != E64) {
            return fail("router_int8: shape mismatch for layer idx=" + std::to_string(key.second));
        }
        const uint32_t E = static_cast<uint32_t>(E64);
        const uint32_t H = static_cast<uint32_t>(H64);
        const uint32_t wpr = H / 4u;

        QuantizedRouterLayer layer{};
        layer.num_experts = E;
        layer.hidden_dim = H;
        layer.q_packed.resize(static_cast<size_t>(E) * wpr);
        if (!read_tensor_bytes(*rl.qw, raw)) return false;
        std::memcpy(layer.q_packed.data(), raw.data(), raw.size());
        (void)qw_is_u32;

        layer.row_sc.resize(E);
        if (!read_tensor_bytes(*rl.sc, raw)) return false;
        if (rl.sc->dtype == "F32") {
            std::memcpy(layer.row_sc.data(), raw.data(), raw.size());
        } else if (rl.sc->dtype == "F16") {
            for (uint32_t e = 0u; e < E; ++e) {
                uint16_t hbits = 0u;
                std::memcpy(&hbits, raw.data() + e * 2u, 2u);
                layer.row_sc[e] = f16_bits_to_f32(hbits);
            }
        } else if (rl.sc->dtype == "BF16") {
            for (uint32_t e = 0u; e < E; ++e) {
                uint16_t bbits = 0u;
                std::memcpy(&bbits, raw.data() + e * 2u, 2u);
                layer.row_sc[e] = bf16_bits_to_f32(bbits);
            }
        } else {
            return fail("router_int8: row_scale must be F32/F16/BF16");
        }
        for (uint32_t e = 0u; e < E; ++e) {
            if (!std::isfinite(layer.row_sc[e])) {
                return fail("router_int8: non-finite row_scale at layer idx=" +
                            std::to_string(key.second) + " row=" + std::to_string(e));
            }
        }

        if (rl.uxn != nullptr) {
            if (rl.uxn->dtype != "U8" || rl.uxn->shape.size() != 1u || rl.uxn->shape[0] != 1u) {
                return fail("router_int8: uses_x_norm must be U8 [1] for layer idx=" +
                            std::to_string(key.second));
            }
            if (!read_tensor_bytes(*rl.uxn, raw) || raw.size() != 1u) return false;
            if (raw[0] > 1u) {
                return fail("router_int8: uses_x_norm must be 0 or 1 for layer idx=" +
                            std::to_string(key.second));
            }
            layer.uses_x_norm = raw[0];
        } else if (is_adaptive) {
            return fail("router_int8: adaptive_mc_int8 missing uses_x_norm for layer idx=" +
                        std::to_string(key.second));
        }

        if (require_mean_restore && rl.mc == nullptr) {
            return fail("router_int8: T18 mean restoration vector missing for layer idx=" +
                        std::to_string(key.second));
        }

        if (rl.mc != nullptr) {
            if (rl.mc->shape.size() != 1u || rl.mc->shape[0] != H64) {
                return fail("router_int8: mean_cone shape mismatch for layer idx=" +
                            std::to_string(key.second));
            }
            if (!read_tensor_bytes(*rl.mc, raw)) return false;
            layer.mean_cone_f16.resize(H);
            layer.mean_cone_f32.resize(H);
            if (rl.mc->dtype == "F16") {
                for (uint32_t d = 0u; d < H; ++d) {
                    uint16_t hbits = 0u;
                    std::memcpy(&hbits, raw.data() + d * 2u, 2u);
                    const float vf = f16_bits_to_f32(hbits);
                    if (!std::isfinite(vf)) return fail("router_int8: non-finite mean_cone");
                    layer.mean_cone_f16[d] = hbits;
                    layer.mean_cone_f32[d] = vf;
                }
            } else if (rl.mc->dtype == "BF16") {
                for (uint32_t d = 0u; d < H; ++d) {
                    uint16_t bbits = 0u;
                    std::memcpy(&bbits, raw.data() + d * 2u, 2u);
                    const float vf = bf16_bits_to_f32(bbits);
                    if (!std::isfinite(vf)) return fail("router_int8: non-finite mean_cone");
                    layer.mean_cone_f32[d] = vf;
                    layer.mean_cone_f16[d] = f32_to_f16_bits(vf);
                }
            } else if (rl.mc->dtype == "F32") {
                for (uint32_t d = 0u; d < H; ++d) {
                    float vf = 0.0f;
                    std::memcpy(&vf, raw.data() + d * 4u, 4u);
                    if (!std::isfinite(vf)) return fail("router_int8: non-finite mean_cone");
                    layer.mean_cone_f32[d] = vf;
                    layer.mean_cone_f16[d] = f32_to_f16_bits(vf);
                }
            } else {
                return fail("router_int8: mean_cone must be F16/BF16/F32");
            }
            layer.has_mean_cone = true;
        }

        if (key.first) tmp.by_moe_ordinal[key.second] = std::move(layer);
        else tmp.by_layer_idx[key.second] = std::move(layer);
    }

    out = std::move(tmp);
    return true;
}

}  // namespace hf::nemochonk::router_int8
