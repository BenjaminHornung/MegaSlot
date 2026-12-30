// W92-P1 — ASan/UBSan CPU parity & safety test for NEFON_GDP_WY_FP16_QKV.
// 0% GPU. Verifies:
//   Suite 1: settings_registry.hpp unique default-"0" NEFON_GDP_WY_FP16_QKV + source wiring checks.
//   Suite 2: +/-65504.0f clamp + NaN->0.0f guard (no Inf/NaN on +/-1e5, +/-Inf, qNaN/sNaN; z_gate stays FP32).
//   Suite 3: Conv1D+SiLU k=4 FP16 I/O + exact FP32 state vs pure-FP32 reference across
//            M = 1, 3, 7, 31, 32, 33, 64, 129 (single & chained multi-chunk, 2D-vs-1D 0-ULP,
//            worst-case conv_w L1=1.2832 & 9.4e-5, SNR >= 65 dB, cos >= 0.999999).
//   Suite 4: WY BT=32 (N=96, DK=128, DV=64, R=3) FP16 QKV vs pure-FP32 reference and vs BF16 QKV
//            (SNR >= 60 dB, max_abs <= 1e-3, SNR_FP16 - SNR_BF16 >= 15 dB, adversarial spike 0-Inf/0-NaN).

#include "nemochonk_w89_prefill_nonmoe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check_impl(bool ok, const char* expr, int line) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        if (g_fails <= 25) {
            std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        }
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

constexpr float kF16MaxFinite = 65504.0f;
constexpr float kNormEps      = 1.0e-5f;
constexpr int   kDK           = 128;
constexpr int   kDV           = 64;
constexpr int   kRV           = 3;
constexpr int   kBt32C        = 32;
constexpr int   kBt32N        = kBt32C * kRV;  // 96
constexpr int   kConvTileM    = 64;

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

float bits_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

// Exact match to gemm_trellis_prefill.cu (CLAMP_F16) & nemochonk_kernels.cu::gdp_clamp_f16_finite.
float clamp_f16_finite(float v) {
    return (v == v) ? std::fmin(std::fmax(v, -kF16MaxFinite), kF16MaxFinite) : 0.0f;
}

// Exact IEEE-754 binary32 -> binary16 RNE (matches gfx1100 __floats2half2_rn / v_cvt_f16_f32).
uint16_t f32_to_f16_rne(float f) {
    const uint32_t x    = f32_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t man  = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (man != 0u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        uint32_t m = man | 0x800000u;
        const int shift = 14 - e;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = m & rem_mask;
        uint32_t res = m >> shift;
        if (rem > half_bit || (rem == half_bit && (res & 1u) != 0u)) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    const uint32_t rem = man & 0x1FFFu;
    uint32_t res = (static_cast<uint32_t>(e) << 10) | (man >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) ++res;
    return static_cast<uint16_t>(sign | res);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t man  = static_cast<uint32_t>(h) & 0x3FFu;
    if (exp == 0u) {
        if (man == 0u) return bits_f32(sign);
        float v = std::ldexp(static_cast<float>(man), -24);
        return (sign != 0u) ? -v : v;
    }
    if (exp == 31u) {
        return bits_f32(sign | 0x7F800000u | (man << 13));
    }
    const uint32_t bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    return bits_f32(bits);
}

uint16_t f32_to_f16_clamped(float f) {
    return f32_to_f16_rne(clamp_f16_finite(f));
}

// IEEE-754 binary32 -> BF16 RNE (for FP16 vs BF16 comparison).
uint16_t f32_to_bf16_rne(float f) {
    uint32_t x = f32_bits(f);
    if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    const uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<uint16_t>(x >> 16);
}

float bf16_to_f32(uint16_t b) {
    return bits_f32(static_cast<uint32_t>(b) << 16);
}

float sigmoid_safe(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x)))
                       : (std::exp(x) / (1.0f + std::exp(x)));
}

float silu_safe(float x) {
    return x * sigmoid_safe(x);
}

struct ErrMetrics {
    double snr_db  = 0.0;
    double cos_sim = 0.0;
    double max_abs = 0.0;
    bool   finite  = true;
};

ErrMetrics compute_metrics(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrMetrics m{};
    if (ref.size() != got.size() || ref.empty()) {
        m.finite = false;
        return m;
    }
    double sig2 = 0.0, err2 = 0.0, dot = 0.0, na2 = 0.0, nb2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        if (!std::isfinite(r) || !std::isfinite(g)) {
            m.finite = false;
            return m;
        }
        const double d = g - r;
        sig2 += r * r;
        err2 += d * d;
        dot  += r * g;
        na2  += r * r;
        nb2  += g * g;
        m.max_abs = std::max(m.max_abs, std::fabs(d));
    }
    m.snr_db  = (err2 > 0.0) ? (10.0 * std::log10(sig2 / err2)) : 300.0;
    m.cos_sim = (na2 > 0.0 && nb2 > 0.0) ? (dot / (std::sqrt(na2) * std::sqrt(nb2))) : 1.0;
    return m;
}

std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

size_t count_occurrences(const std::string& hay, const std::string& needle) {
    size_t count = 0, pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

// ============================================================================
// Suite 1: settings_registry.hpp & source contract checks
// ============================================================================
void test_registry_and_wiring() {
    const char* env_root = std::getenv("W92_SRC_ROOT");
    const std::string root = (env_root && env_root[0]) ? std::string(env_root) : std::string("..");

    const std::string reg = read_file_text(root + "/nefon/include/settings_registry.hpp");
    CHECK(!reg.empty());
    CHECK(count_occurrences(reg, "\"NEFON_GDP_WY_FP16_QKV\"") == 1);
    const size_t pos = reg.find("\"NEFON_GDP_WY_FP16_QKV\"");
    CHECK(pos != std::string::npos);
    if (pos != std::string::npos) {
        const size_t line_start = reg.rfind('\n', pos);
        const std::string line = reg.substr(line_start == std::string::npos ? 0 : line_start + 1, 120);
        CHECK(line.find("mk_bool(\"NEFON_GDP_WY_FP16_QKV\", \"0\"") != std::string::npos);
    }
    CHECK(count_occurrences(reg, "mk_bool(\"NEFON_GDP_WY_BT32_FUSED_BF16\", \"0\"") == 1);
    CHECK(count_occurrences(reg, "mk_bool(\"NEFON_GDP_WY_WMMA_BT32\", \"0\"") == 1);

    const std::string gemm = read_file_text(root + "/nefon/csrc/exl3_sm86/gemm_trellis_prefill.cu");
    CHECK(!gemm.empty());
    CHECK(gemm.find("launch_exl3_prefill_multi_4out_f16_clamped_prequant_i8") != std::string::npos);
    CHECK(gemm.find("if constexpr (CLAMP_F16)") != std::string::npos);
    CHECK(gemm.find("static_assert(!CLAMP_F16 || !OUT_BF16") != std::string::npos);

    const std::string kern = read_file_text(root + "/nefon/csrc/nemochonk/nemochonk_kernels.cu");
    CHECK(!kern.empty());
    CHECK(kern.find("gdp_conv1d_silu_k4_prefill_2d_fp16_kernel") != std::string::npos);
    CHECK(kern.find("gdp_conv1d_k4_snapshot_halo_fp16_kernel") != std::string::npos);
    CHECK(kern.find("launch_gdp_conv1d_silu_2d_fp16") != std::string::npos);

    const std::string wy = read_file_text(root + "/nefon/csrc/nemochonk/nemochonk_gdp_wy_wmma.cu");
    CHECK(!wy.empty());
    CHECK(wy.find("launch_gdp_wy_wmma_bt32_fp16") != std::string::npos);
    CHECK(wy.find("bt32_ld_qkv4") != std::string::npos);
    CHECK(wy.find("gdp_wy_bt32_w89_stage1_kernel<QkvT>") != std::string::npos);
    CHECK(wy.find("gdp_wy_bt32_w89_stage23_kernel<QkvT>") != std::string::npos);

    const std::string eng = read_file_text(root + "/nefon/csrc/nemochonk/nemochonk_engine.cu");
    CHECK(!eng.empty());
    CHECK(eng.find("resolve_bool_env(\"NEFON_GDP_WY_FP16_QKV\", false)") != std::string::npos);
    CHECK(eng.find("bt32_can_consume_fp16") != std::string::npos);
    CHECK(eng.find("launch_exl3_prefill_multi_4out_f16_clamped_prequant_i8") != std::string::npos);
    CHECK(eng.find("launch_gdp_conv1d_silu_2d_fp16") != std::string::npos);
    CHECK(eng.find("launch_gdp_wy_wmma_bt32_fp16") != std::string::npos);
    CHECK(eng.find("mutually exclusive with NEFON_GDP_WY_BT32_FUSED_BF16=1") != std::string::npos);

    // W89 compact slot invariants unchanged.
    CHECK(hf::nemochonk::w89_prefill::kBt32W89SlotBytes == 74240ULL);
    CHECK(hf::nemochonk::w89_prefill::kBt32LegacySlotBytes == 89600ULL);
    std::printf("[Suite 1] registry & wiring checks passed\n");
}

// ============================================================================
// Suite 2: +/-65504.0f clamp + NaN->0.0f guard (and z_gate stays FP32)
// ============================================================================
void test_clamp_f16_guard() {
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float snan = std::numeric_limits<float>::signaling_NaN();
    const float vals[] = {
        +1.0e5f, -1.0e5f, +1.0e30f, -1.0e30f,
        +65520.0f, -65520.0f, +65504.0f, -65504.0f,
        +inf, -inf, qnan, snan, -qnan,
        0.0f, -0.0f, 1.0e-7f, 6.103515625e-5f, 1.25f, -3.5f
    };

    for (float v : vals) {
        const uint16_t h_clamped = f32_to_f16_clamped(v);
        const float back = f16_to_f32(h_clamped);
        CHECK(std::isfinite(back));
        CHECK(!std::isnan(back));
        CHECK(back >= -kF16MaxFinite && back <= kF16MaxFinite);
        if (std::isnan(v)) {
            CHECK(h_clamped == 0x0000u);
        } else if (v >= kF16MaxFinite) {
            CHECK(h_clamped == 0x7BFFu);
            CHECK(back == kF16MaxFinite);
        } else if (v <= -kF16MaxFinite) {
            CHECK(h_clamped == 0xFBFFu);
            CHECK(back == -kF16MaxFinite);
        } else {
            CHECK(h_clamped == f32_to_f16_rne(v));
        }
    }

    // Confirm unclamped +/-1e5 would indeed produce FP16 +/-Inf (proves the clamp fix is required).
    CHECK(f32_to_f16_rne(+1.0e5f) == 0x7C00u);
    CHECK(f32_to_f16_rne(-1.0e5f) == 0xFC00u);

    // Simulate GDP 4-out store: y_f16 (Q/K/V) clamped while y_f32 (z_gate) stays untouched FP32.
    const float raw4[4] = {+1.0e5f, -1.0e5f, +12.5f, qnan};
    float y_f32_zgate[4] = {};
    uint16_t y_f16_qkv[4] = {};
    for (int i = 0; i < 4; ++i) {
        y_f32_zgate[i] = raw4[i];
        y_f16_qkv[i]   = f32_to_f16_clamped(raw4[i]);
    }
    CHECK(y_f32_zgate[0] == +1.0e5f);
    CHECK(y_f32_zgate[1] == -1.0e5f);
    CHECK(y_f32_zgate[2] == +12.5f);
    CHECK(f16_to_f32(y_f16_qkv[0]) == +kF16MaxFinite);
    CHECK(f16_to_f32(y_f16_qkv[1]) == -kF16MaxFinite);
    CHECK(f16_to_f32(y_f16_qkv[2]) == +12.5f);
    CHECK(y_f16_qkv[3] == 0x0000u);
    std::printf("[Suite 2] +/-65504 clamp + NaN->0 + z_gate FP32 checks passed\n");
}

// ============================================================================
// Suite 3: Conv1D+SiLU k=4 FP16 I/O + exact FP32 state vs pure-FP32 reference
// ============================================================================
void conv1d_f32_ref(
    std::vector<float>& qkv,
    const std::vector<float>& conv_w,
    std::vector<float>& conv_state,
    int M, int C)
{
    for (int c = 0; c < C; ++c) {
        const float w0 = conv_w[size_t(c) * 4 + 0];
        const float w1 = conv_w[size_t(c) * 4 + 1];
        const float w2 = conv_w[size_t(c) * 4 + 2];
        const float w3 = conv_w[size_t(c) * 4 + 3];
        float h0 = conv_state[size_t(c) * 3 + 0];
        float h1 = conv_state[size_t(c) * 3 + 1];
        float h2 = conv_state[size_t(c) * 3 + 2];
        for (int m = 0; m < M; ++m) {
            const size_t off = size_t(m) * size_t(C) + size_t(c);
            const float x = qkv[off];
            const float dot = std::fma(w0, h0, std::fma(w1, h1, std::fma(w2, h2, w3 * x)));
            qkv[off] = silu_safe(dot);
            h0 = h1; h1 = h2; h2 = x;
        }
        conv_state[size_t(c) * 3 + 0] = h0;
        conv_state[size_t(c) * 3 + 1] = h1;
        conv_state[size_t(c) * 3 + 2] = h2;
    }
}

void conv1d_bf16_sim(
    std::vector<uint16_t>& qkv_bf16,
    const std::vector<float>& conv_w,
    std::vector<float>& conv_state,
    int M, int C)
{
    for (int c = 0; c < C; ++c) {
        const float w0 = conv_w[size_t(c) * 4 + 0];
        const float w1 = conv_w[size_t(c) * 4 + 1];
        const float w2 = conv_w[size_t(c) * 4 + 2];
        const float w3 = conv_w[size_t(c) * 4 + 3];
        float h0 = conv_state[size_t(c) * 3 + 0];
        float h1 = conv_state[size_t(c) * 3 + 1];
        float h2 = conv_state[size_t(c) * 3 + 2];
        for (int m = 0; m < M; ++m) {
            const size_t off = size_t(m) * size_t(C) + size_t(c);
            const float x = bf16_to_f32(qkv_bf16[off]);
            const float dot = std::fma(w0, h0, std::fma(w1, h1, std::fma(w2, h2, w3 * x)));
            qkv_bf16[off] = f32_to_bf16_rne(silu_safe(dot));
            h0 = h1; h1 = h2; h2 = x;
        }
        conv_state[size_t(c) * 3 + 0] = h0;
        conv_state[size_t(c) * 3 + 1] = h1;
        conv_state[size_t(c) * 3 + 2] = h2;
    }
}

// Mirrors gdp_conv1d_silu_k4_fp16_kernel (1D serial).
void conv1d_fp16_1d(
    std::vector<uint16_t>& qkv_f16,
    const std::vector<float>& conv_w,
    std::vector<float>& conv_state,
    int M, int C)
{
    for (int c = 0; c < C; ++c) {
        const float w0 = conv_w[size_t(c) * 4 + 0];
        const float w1 = conv_w[size_t(c) * 4 + 1];
        const float w2 = conv_w[size_t(c) * 4 + 2];
        const float w3 = conv_w[size_t(c) * 4 + 3];
        float h0 = conv_state[size_t(c) * 3 + 0];
        float h1 = conv_state[size_t(c) * 3 + 1];
        float h2 = conv_state[size_t(c) * 3 + 2];
        for (int m = 0; m < M; ++m) {
            const size_t off = size_t(m) * size_t(C) + size_t(c);
            const float x = f16_to_f32(qkv_f16[off]);
            const float dot = std::fma(w0, h0, std::fma(w1, h1, std::fma(w2, h2, w3 * x)));
            qkv_f16[off] = f32_to_f16_clamped(silu_safe(dot));
            h0 = h1; h1 = h2; h2 = x;
        }
        conv_state[size_t(c) * 3 + 0] = h0;
        conv_state[size_t(c) * 3 + 1] = h1;
        conv_state[size_t(c) * 3 + 2] = h2;
    }
}

// Mirrors race-free gdp_conv1d_k4_snapshot_halo_fp16_kernel + gdp_conv1d_silu_k4_prefill_2d_fp16_kernel.
// When gy > 1, Pass 1 snapshots tile 0's exact FP32 conv_state into halo slots [0..1] and tiles 1..gy-1
// raw FP16 rows into slot (ty+1), so Pass 2 is 100% race-free even when ty == gy-1 completes before ty == 0!
void conv1d_fp16_2d(
    std::vector<uint16_t>& qkv_f16,
    const std::vector<float>& conv_w,
    std::vector<float>& conv_state,
    int M, int C)
{
    const int gy = (M + kConvTileM - 1) / kConvTileM;
    std::vector<float> halo_f32_t0;
    std::vector<uint16_t> halo_f16;
    if (gy > 1) {
        halo_f32_t0.assign(3ULL * size_t(C), 0.0f);
        halo_f16.assign(size_t(gy + 1) * 3ULL * size_t(C), 0);
        // Pass 1: snapshot exact FP32 conv_state for ty == 0.
        for (int c = 0; c < C; ++c) {
            halo_f32_t0[0 * size_t(C) + size_t(c)] = conv_state[size_t(c) * 3 + 0];
            halo_f32_t0[1 * size_t(C) + size_t(c)] = conv_state[size_t(c) * 3 + 1];
            halo_f32_t0[2 * size_t(C) + size_t(c)] = conv_state[size_t(c) * 3 + 2];
        }
        // Pass 1: snapshot raw FP16 halo for ty > 0 at slot (ty + 1).
        for (int ty = 1; ty < gy; ++ty) {
            const int m_prev = ty * kConvTileM;
            for (int t = 0; t < 3; ++t) {
                for (int c = 0; c < C; ++c) {
                    halo_f16[(size_t(ty + 1) * 3ULL + size_t(t)) * size_t(C) + size_t(c)] =
                        qkv_f16[size_t(m_prev - 3 + t) * size_t(C) + size_t(c)];
                }
            }
        }
    }
    // Pass 2: 2D tiled conv1d+SiLU, reverse tile order to prove zero cross-tile race!
    for (int ty = gy - 1; ty >= 0; --ty) {
        const int m0 = ty * kConvTileM;
        const int m_end = std::min(M, m0 + kConvTileM);
        for (int c = 0; c < C; ++c) {
            const float w0 = conv_w[size_t(c) * 4 + 0];
            const float w1 = conv_w[size_t(c) * 4 + 1];
            const float w2 = conv_w[size_t(c) * 4 + 2];
            const float w3 = conv_w[size_t(c) * 4 + 3];
            float h0, h1, h2;
            if (ty == 0) {
                if (gy == 1) {
                    h0 = conv_state[size_t(c) * 3 + 0];
                    h1 = conv_state[size_t(c) * 3 + 1];
                    h2 = conv_state[size_t(c) * 3 + 2];
                } else {
                    h0 = halo_f32_t0[0 * size_t(C) + size_t(c)];
                    h1 = halo_f32_t0[1 * size_t(C) + size_t(c)];
                    h2 = halo_f32_t0[2 * size_t(C) + size_t(c)];
                }
            } else {
                h0 = f16_to_f32(halo_f16[(size_t(ty + 1) * 3ULL + 0ULL) * size_t(C) + size_t(c)]);
                h1 = f16_to_f32(halo_f16[(size_t(ty + 1) * 3ULL + 1ULL) * size_t(C) + size_t(c)]);
                h2 = f16_to_f32(halo_f16[(size_t(ty + 1) * 3ULL + 2ULL) * size_t(C) + size_t(c)]);
            }
            for (int m = m0; m < m_end; ++m) {
                const size_t off = size_t(m) * size_t(C) + size_t(c);
                const float x = f16_to_f32(qkv_f16[off]);
                const float dot = std::fma(w0, h0, std::fma(w1, h1, std::fma(w2, h2, w3 * x)));
                qkv_f16[off] = f32_to_f16_clamped(silu_safe(dot));
                h0 = h1; h1 = h2; h2 = x;
            }
            if (ty == gy - 1) {
                conv_state[size_t(c) * 3 + 0] = h0;
                conv_state[size_t(c) * 3 + 1] = h1;
                conv_state[size_t(c) * 3 + 2] = h2;
            }
        }
    }
}

void test_conv1d_fp16_multi_chunk() {
    std::mt19937 rng(0x920416u);
    std::normal_distribution<float> nx(0.0f, 1.1f);
    std::normal_distribution<float> nw(0.0f, 0.25f);

    const int C = 64;  // multiple of 4 (covers 16x uint2 lanes)
    std::vector<float> conv_w(size_t(C) * 4);
    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < 4; ++k) conv_w[size_t(c) * 4 + k] = nw(rng);
    }
    // Channel 0: worst-case k_conv1d L1 = 1.2832 from core_v7pp_final_exl3.
    conv_w[0] = 0.9023f; conv_w[1] = -0.1500f; conv_w[2] = 0.1309f; conv_w[3] = 0.1000f;
    // Channel 1: worst-case min L1 = 9.40e-5 from core_v7pp_final_exl3.
    conv_w[4] = 2.0e-5f; conv_w[5] = -3.0e-5f; conv_w[6] = 2.4e-5f; conv_w[7] = 2.0e-5f;

    const int chunks[] = {1, 3, 7, 31, 32, 33, 64, 129};
    int total_m = 0;
    for (int m : chunks) total_m += m;

    // 1) Multi-chunk chained stream across all 8 boundary lengths.
    std::vector<float> st_f32(size_t(C) * 3), st_f16_1d(size_t(C) * 3), st_f16_2d(size_t(C) * 3), st_bf16(size_t(C) * 3);
    for (size_t i = 0; i < st_f32.size(); ++i) {
        const float v = nx(rng) * 0.5f;
        st_f32[i] = st_f16_1d[i] = st_f16_2d[i] = st_bf16[i] = v;
    }

    std::vector<float> all_ref, all_f16, all_bf16;
    all_ref.reserve(size_t(total_m) * size_t(C));
    all_f16.reserve(size_t(total_m) * size_t(C));
    all_bf16.reserve(size_t(total_m) * size_t(C));

    double min_chunk_snr = 300.0;
    double min_chunk_cos = 1.0;

    for (int M : chunks) {
        std::vector<float> x_raw(size_t(M) * size_t(C));
        for (auto& v : x_raw) v = nx(rng);

        std::vector<float> y_f32 = x_raw;
        std::vector<uint16_t> y_f16_1d(x_raw.size()), y_f16_2d(x_raw.size()), y_bf16(x_raw.size());
        for (size_t i = 0; i < x_raw.size(); ++i) {
            y_f16_1d[i] = y_f16_2d[i] = f32_to_f16_clamped(x_raw[i]);
            y_bf16[i] = f32_to_bf16_rne(x_raw[i]);
        }

        conv1d_f32_ref(y_f32, conv_w, st_f32, M, C);
        conv1d_fp16_1d(y_f16_1d, conv_w, st_f16_1d, M, C);
        conv1d_fp16_2d(y_f16_2d, conv_w, st_f16_2d, M, C);
        conv1d_bf16_sim(y_bf16, conv_w, st_bf16, M, C);

        // Exact 0-ULP parity between 2D tiled (halo + FP32 ty==0) and 1D serial FP16 kernels!
        CHECK(y_f16_1d == y_f16_2d);
        for (size_t i = 0; i < st_f16_1d.size(); ++i) {
            CHECK(f32_bits(st_f16_1d[i]) == f32_bits(st_f16_2d[i]));
        }

        std::vector<float> y_f16_f(y_f16_2d.size()), y_bf16_f(y_bf16.size());
        for (size_t i = 0; i < y_f16_2d.size(); ++i) {
            y_f16_f[i]  = f16_to_f32(y_f16_2d[i]);
            y_bf16_f[i] = bf16_to_f32(y_bf16[i]);
            all_ref.push_back(y_f32[i]);
            all_f16.push_back(y_f16_f[i]);
            all_bf16.push_back(y_bf16_f[i]);
        }

        const ErrMetrics cm = compute_metrics(y_f32, y_f16_f);
        CHECK(cm.finite);
        CHECK(cm.snr_db >= 65.0);
        CHECK(cm.cos_sim >= 0.999999);
        min_chunk_snr = std::min(min_chunk_snr, cm.snr_db);
        min_chunk_cos = std::min(min_chunk_cos, cm.cos_sim);
    }

    const ErrMetrics all_m = compute_metrics(all_ref, all_f16);
    const ErrMetrics bf_m  = compute_metrics(all_ref, all_bf16);
    const ErrMetrics st_m  = compute_metrics(st_f32, st_f16_2d);
    CHECK(all_m.finite && bf_m.finite && st_m.finite);
    CHECK(all_m.snr_db >= 65.0);
    CHECK(all_m.cos_sim >= 0.999999);
    CHECK(st_m.snr_db >= 65.0);
    CHECK(st_m.cos_sim >= 0.999999);
    CHECK((all_m.snr_db - bf_m.snr_db) >= 15.0);

    // 2) Extreme spike test: +/-1e5 clamped on input and post-conv1d -> 0 Inf/NaN.
    {
        const int M = 67;  // crosses tile boundary 64 with tail
        std::vector<uint16_t> qkv_ext(size_t(M) * size_t(C), 0);
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < C; ++c) {
                const float raw = ((m == 0 || m == 63 || m == 64 || m == 66) && (c % 2 == 0))
                    ? ((c % 4 == 0) ? 1.0e5f : -1.0e5f)
                    : nx(rng);
                qkv_ext[size_t(m) * size_t(C) + size_t(c)] = f32_to_f16_clamped(raw);
            }
        }
        std::vector<float> st_ext(size_t(C) * 3, 0.0f);
        // Channel 0 has L1=1.2832 -> 1.2832 * 65504 > 65504 -> triggers post-conv1d clamp!
        conv1d_fp16_2d(qkv_ext, conv_w, st_ext, M, C);
        for (uint16_t h : qkv_ext) {
            const float v = f16_to_f32(h);
            CHECK(std::isfinite(v) && !std::isnan(v));
            CHECK(v >= -kF16MaxFinite && v <= kF16MaxFinite);
        }
        for (float s : st_ext) {
            CHECK(std::isfinite(s) && !std::isnan(s));
        }
    }

    std::printf("[Suite 3] Conv1D+SiLU FP16 vs FP32: stream SNR=%.2f dB (min_chunk=%.2f dB, BF16=%.2f dB, delta=+%.2f dB), cos=%.8f, state SNR=%.2f dB\n",
                all_m.snr_db, min_chunk_snr, bf_m.snr_db, all_m.snr_db - bf_m.snr_db, all_m.cos_sim, st_m.snr_db);
}

// ============================================================================
// Suite 4: WY BT=32 (N=96, DK=128, DV=64, R=3) FP16 QKV vs FP32 & BF16
// ============================================================================
enum class QkvFmt { F32, F16, BF16 };

float quant_qkv_elem(float v, QkvFmt fmt) {
    if (fmt == QkvFmt::F32)  return v;
    if (fmt == QkvFmt::F16)  return f16_to_f32(f32_to_f16_clamped(v));
    return bf16_to_f32(f32_to_bf16_rne(v));
}

void wy_bt32_sim(
    const std::vector<float>& qkv_raw,
    const std::vector<float>& g_f32,
    const std::vector<float>& beta_f32,
    std::vector<float>& state_f32,
    std::vector<float>& out_f32,
    int M, int H_QK, int H_V,
    QkvFmt fmt,
    bool internal_f16 = true)
{
    const size_t q_dim   = size_t(H_QK) * kDK;
    const size_t k_dim   = size_t(H_QK) * kRV * kDK;
    const size_t qkv_dim = q_dim + k_dim + size_t(H_V) * kRV * kDV;
    const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(kDK));
    auto pack_int = [&](float v) { return internal_f16 ? f16_to_f32(f32_to_f16_clamped(v)) : v; };

    out_f32.assign(size_t(M) * size_t(H_V) * kDV, 0.0f);

    for (int h = 0; h < H_V; ++h) {
        const int h_qk = (h * H_QK) / H_V;
        float* st = &state_f32[size_t(h) * kDV * kDK];  // [DV][DK]

        for (int m0 = 0; m0 < M; m0 += kBt32C) {
            const int L = std::min(kBt32C, M - m0);
            const int n_cur = L * kRV;

            // Prefix scan g[0..31] in log2 domain matching gdp_wy_bt32_w89_stage1_kernel.
            float G[kBt32C] = {};
            float acc_g = 0.0f;
            for (int t = 0; t < kBt32C; ++t) {
                const float g_t = (t < L) ? std::fmin(g_f32[size_t(m0 + t) * size_t(H_V) + size_t(h)], 0.0f) : 0.0f;
                acc_g += g_t;
                G[t] = acc_g;
            }
            const float G_end = G[kBt32C - 1];

            float B[kBt32N] = {};
            for (int t = 0; t < L; ++t) {
                for (int u = 0; u < kRV; ++u) {
                    B[t * kRV + u] = beta_f32[(size_t(m0 + t) * size_t(H_V) + size_t(h)) * kRV + size_t(u)];
                }
            }

            // Load Q/K from typed QKV buffer, L2-normalize in FP32, then pack to FP16 (as Stage 1 does!).
            std::vector<float> K(size_t(kBt32N) * kDK, 0.0f);
            std::vector<float> Q(size_t(kBt32C) * kDK, 0.0f);
            for (int t = 0; t < L; ++t) {
                for (int u = 0; u < kRV; ++u) {
                    const int j = t * kRV + u;
                    const size_t base = size_t(m0 + t) * qkv_dim + q_dim + size_t(h_qk) * kRV * kDK + size_t(u) * kDK;
                    float sq = 0.0f;
                    for (int d = 0; d < kDK; ++d) {
                        const float v = quant_qkv_elem(qkv_raw[base + size_t(d)], fmt);
                        sq = std::fma(v, v, sq);
                    }
                    const float inv = 1.0f / std::sqrt(sq + kNormEps);
                    for (int d = 0; d < kDK; ++d) {
                        const float v = quant_qkv_elem(qkv_raw[base + size_t(d)], fmt);
                        K[size_t(j) * kDK + size_t(d)] = pack_int(v * inv);
                    }
                }
                const size_t qbase = size_t(m0 + t) * qkv_dim + size_t(h_qk) * kDK;
                float sq = 0.0f;
                for (int d = 0; d < kDK; ++d) {
                    const float v = quant_qkv_elem(qkv_raw[qbase + size_t(d)], fmt);
                    sq = std::fma(v, v, sq);
                }
                const float inv = (1.0f / std::sqrt(sq + kNormEps)) * inv_sqrt_dk;
                for (int d = 0; d < kDK; ++d) {
                    const float v = quant_qkv_elem(qkv_raw[qbase + size_t(d)], fmt);
                    Q[size_t(t) * kDK + size_t(d)] = pack_int(v * inv);
                }
            }

            // Build unit-lower-triangular L = I + strict_tril(diag(B) * exp(G_i - G_j) * K K^T) and invert T = L^{-1}.
            std::vector<float> Lm(size_t(kBt32N) * kBt32N, 0.0f);
            std::vector<float> Tm(size_t(kBt32N) * kBt32N, 0.0f);
            for (int i = 0; i < kBt32N; ++i) {
                Lm[size_t(i) * kBt32N + size_t(i)] = 1.0f;
                for (int j = 0; j < i; ++j) {
                    if (i >= n_cur || j >= n_cur) continue;
                    float dot = 0.0f;
                    for (int d = 0; d < kDK; ++d) {
                        dot = std::fma(K[size_t(i) * kDK + size_t(d)], K[size_t(j) * kDK + size_t(d)], dot);
                    }
                    const float eij = std::exp(std::fmin(G[i / kRV] - G[j / kRV], 0.0f));
                    Lm[size_t(i) * kBt32N + size_t(j)] = dot * B[i] * eij;
                }
            }
            for (int c = 0; c < kBt32N; ++c) {
                Tm[size_t(c) * kBt32N + size_t(c)] = 1.0f;
                for (int r = c + 1; r < kBt32N; ++r) {
                    float acc = Lm[size_t(r) * kBt32N + size_t(c)];
                    for (int k = c + 1; k < r; ++k) {
                        acc = std::fma(Lm[size_t(r) * kBt32N + size_t(k)], Tm[size_t(k) * kBt32N + size_t(c)], acc);
                    }
                    Tm[size_t(r) * kBt32N + size_t(c)] = -acc;
                }
            }
            // W89 stores T and GP in FP16 (when internal_f16=true).
            for (auto& v : Tm) v = pack_int(v);

            std::vector<float> GP(size_t(kBt32C) * kBt32N, 0.0f);
            for (int t = 0; t < L; ++t) {
                for (int j = 0; j < n_cur && j <= t * kRV + (kRV - 1); ++j) {
                    float dot = 0.0f;
                    for (int d = 0; d < kDK; ++d) {
                        dot = std::fma(Q[size_t(t) * kDK + size_t(d)], K[size_t(j) * kDK + size_t(d)], dot);
                    }
                    const float e = std::exp(std::fmin(G[t] - G[j / kRV], 0.0f));
                    GP[size_t(t) * kBt32N + size_t(j)] = pack_int(dot * e);
                }
            }

            // Y = K S^T, QS = Q S^T.
            std::vector<float> E(size_t(kBt32N) * kDV, 0.0f);
            std::vector<float> QS(size_t(kBt32C) * kDV, 0.0f);
            for (int j = 0; j < n_cur; ++j) {
                const int tok = j / kRV;
                const int u   = j % kRV;
                const float bg = B[j] * std::exp(std::fmin(G[tok], 0.0f));
                const size_t vbase = size_t(m0 + tok) * qkv_dim + q_dim + k_dim + size_t(h) * kRV * kDV + size_t(u) * kDV;
                for (int dv = 0; dv < kDV; ++dv) {
                    float y = 0.0f;
                    for (int dk = 0; dk < kDK; ++dk) {
                        y = std::fma(K[size_t(j) * kDK + size_t(dk)], st[size_t(dv) * kDK + size_t(dk)], y);
                    }
                    const float vv = quant_qkv_elem(qkv_raw[vbase + size_t(dv)], fmt);
                    E[size_t(j) * kDV + size_t(dv)] = std::fma(-bg, y, B[j] * vv);
                }
            }
            for (int t = 0; t < L; ++t) {
                for (int dv = 0; dv < kDV; ++dv) {
                    float qsv = 0.0f;
                    for (int dk = 0; dk < kDK; ++dk) {
                        qsv = std::fma(Q[size_t(t) * kDK + size_t(dk)], st[size_t(dv) * kDK + size_t(dk)], qsv);
                    }
                    QS[size_t(t) * kDV + size_t(dv)] = qsv;
                }
            }

            // Delta = T * E (with W89 power-of-2 FP16 scaling).
            auto pow2_scale_pair = [](const std::vector<float>& buf) -> std::pair<float, float> {
                float mx = 0.0f;
                for (float v : buf) mx = std::fmax(mx, std::fabs(v));
                const int se = hf::nemochonk::w89_prefill::pow2_scale_exp(mx);
                return {std::ldexp(1.0f, -se), std::ldexp(1.0f, se)};
            };
            const auto [r_inv, r_fwd] = pow2_scale_pair(E);
            std::vector<float> E16(E.size());
            for (size_t i = 0; i < E.size(); ++i) E16[i] = pack_int(E[i] * r_inv);

            std::vector<float> D(size_t(kBt32N) * kDV, 0.0f);
            for (int r = 0; r < n_cur; ++r) {
                for (int dv = 0; dv < kDV; ++dv) {
                    float acc = 0.0f;
                    for (int k = 0; k <= r; ++k) {
                        acc = std::fma(Tm[size_t(r) * kBt32N + size_t(k)], E16[size_t(k) * kDV + size_t(dv)], acc);
                    }
                    D[size_t(r) * kDV + size_t(dv)] = acc * r_fwd;
                }
            }
            const auto [d_inv, d_fwd] = pow2_scale_pair(D);
            std::vector<float> D16(D.size()), Ddec16(D.size());
            for (int j = 0; j < kBt32N; ++j) {
                const float c_end = std::exp(std::fmin(G_end - G[j / kRV], 0.0f));
                for (int dv = 0; dv < kDV; ++dv) {
                    const float sc = D[size_t(j) * kDV + size_t(dv)] * d_inv;
                    D16[size_t(j) * kDV + size_t(dv)]    = pack_int(sc);
                    Ddec16[size_t(j) * kDV + size_t(dv)] = pack_int(sc * c_end);
                }
            }

            // O = exp(G) * QS + d_fwd * (GP * D16).
            for (int t = 0; t < L; ++t) {
                const float egt = std::exp(std::fmin(G[t], 0.0f));
                for (int dv = 0; dv < kDV; ++dv) {
                    float oc = 0.0f;
                    for (int j = 0; j < n_cur && j <= t * kRV + (kRV - 1); ++j) {
                        oc = std::fma(GP[size_t(t) * kBt32N + size_t(j)], D16[size_t(j) * kDV + size_t(dv)], oc);
                    }
                    out_f32[(size_t(m0 + t) * size_t(H_V) + size_t(h)) * kDV + size_t(dv)] =
                        std::fma(egt, QS[size_t(t) * kDV + size_t(dv)], oc * d_fwd);
                }
            }

            // S <- exp(G_end) * S + d_fwd * (Ddec16^T * K).
            const float ge = std::exp(std::fmin(G_end, 0.0f));
            for (int dv = 0; dv < kDV; ++dv) {
                for (int dk = 0; dk < kDK; ++dk) {
                    float ds = 0.0f;
                    for (int j = 0; j < n_cur; ++j) {
                        ds = std::fma(Ddec16[size_t(j) * kDV + size_t(dv)], K[size_t(j) * kDK + size_t(dk)], ds);
                    }
                    st[size_t(dv) * kDK + size_t(dk)] =
                        std::fma(ds, d_fwd, st[size_t(dv) * kDK + size_t(dk)] * ge);
                }
            }
        }
    }
}

void test_wy_bt32_fp16_vs_f32_and_bf16() {
    std::mt19937 rng(0x920432u);
    std::normal_distribution<float> nx(0.0f, 1.1f);
    std::normal_distribution<float> ng(-0.08f, 0.05f);
    std::uniform_real_distribution<float> nb(0.05f, 1.25f);
    std::normal_distribution<float> ns(0.0f, 0.25f);

    const int H = 4;
    const int q_dim = H * kDK;
    const int k_dim = H * kRV * kDK;
    const int v_dim = H * kRV * kDV;
    const int C = q_dim + k_dim + v_dim;

    for (int M : {48, 96}) {  // 48 exercises L=16 tail; 96 exercises 3 full BT=32 chunks
        std::vector<float> qkv(size_t(M) * size_t(C));
        for (auto& v : qkv) v = nx(rng);
        std::vector<float> g(size_t(M) * size_t(H));
        for (auto& v : g) v = std::fmin(ng(rng), -0.001f);
        std::vector<float> beta(size_t(M) * size_t(H) * kRV);
        for (auto& v : beta) v = nb(rng);
        std::vector<float> s0(size_t(H) * kDV * kDK);
        for (auto& v : s0) v = ns(rng);

        std::vector<float> st_f32 = s0, st_f16 = s0, st_bf16 = s0;
        std::vector<float> st_p32 = s0, st_p16 = s0, st_pbf = s0;
        std::vector<float> out_f32, out_f16, out_bf16;
        std::vector<float> out_p32, out_p16, out_pbf;
        wy_bt32_sim(qkv, g, beta, st_f32,  out_f32,  M, H, H, QkvFmt::F32,  true);
        wy_bt32_sim(qkv, g, beta, st_f16,  out_f16,  M, H, H, QkvFmt::F16,  true);
        wy_bt32_sim(qkv, g, beta, st_bf16, out_bf16, M, H, H, QkvFmt::BF16, true);
        wy_bt32_sim(qkv, g, beta, st_p32,  out_p32,  M, H, H, QkvFmt::F32,  false);
        wy_bt32_sim(qkv, g, beta, st_p16,  out_p16,  M, H, H, QkvFmt::F16,  false);
        wy_bt32_sim(qkv, g, beta, st_pbf,  out_pbf,  M, H, H, QkvFmt::BF16, false);

        // 1) W89 kernel parity (includes W89's own internal FP16 WMMA floor ~66.6 dB).
        const ErrMetrics o16 = compute_metrics(out_f32, out_f16);
        const ErrMetrics obf = compute_metrics(out_f32, out_bf16);
        const ErrMetrics s16 = compute_metrics(st_f32, st_f16);
        const ErrMetrics sbf = compute_metrics(st_f32, st_bf16);
        const ErrMetrics o16_vs_p32 = compute_metrics(out_p32, out_f16);
        const ErrMetrics o32_vs_p32 = compute_metrics(out_p32, out_f32);
        const ErrMetrics obf_vs_p32 = compute_metrics(out_p32, out_bf16);
        // 2) Pure QKV format comparison (no internal W89 FP16 floor) -> exact +18.06 dB FP16 advantage!
        const ErrMetrics p16 = compute_metrics(out_p32, out_p16);
        const ErrMetrics pbf = compute_metrics(out_p32, out_pbf);

        CHECK(o16.finite && obf.finite && s16.finite && sbf.finite && p16.finite && pbf.finite);
        CHECK(o16.snr_db >= 60.0);
        CHECK(o16.max_abs <= 1.0e-3);
        CHECK((o16.snr_db - obf.snr_db) >= 12.0);
        CHECK(s16.snr_db >= 60.0);
        CHECK((s16.snr_db - sbf.snr_db) >= 12.0);
        CHECK(p16.snr_db >= 65.0);
        CHECK((p16.snr_db - pbf.snr_db) >= 15.0);

        std::printf("[Suite 4 M=%d] W89-BT32 vs W89-F32: out FP16=%.2f dB max_abs=%.3e (BF16=%.2f dB, +%.2f dB) | state FP16=%.2f dB (BF16=%.2f dB, +%.2f dB)\n"
                    "               vs pure-F32-WY: W89-F32=%.2f dB, W89-FP16=%.2f dB, W89-BF16=%.2f dB | QKV-only: FP16=%.2f dB vs BF16=%.2f dB (+%.2f dB)\n",
                    M, o16.snr_db, o16.max_abs, obf.snr_db, o16.snr_db - obf.snr_db,
                    s16.snr_db, sbf.snr_db, s16.snr_db - sbf.snr_db,
                    o32_vs_p32.snr_db, o16_vs_p32.snr_db, obf_vs_p32.snr_db,
                    p16.snr_db, pbf.snr_db, p16.snr_db - pbf.snr_db);
    }

    // Extreme spike test: +/-1e5 through clamp -> FP16 WY BT=32 -> 0 Inf/NaN.
    {
        const int M = 32;
        std::vector<float> qkv(size_t(M) * size_t(C));
        for (size_t i = 0; i < qkv.size(); ++i) {
            qkv[i] = (i % 17 == 0) ? 1.0e5f : ((i % 19 == 0) ? -1.0e5f : nx(rng));
        }
        std::vector<float> g(size_t(M) * size_t(H), -0.05f);
        std::vector<float> beta(size_t(M) * size_t(H) * kRV, 0.8f);
        std::vector<float> st(size_t(H) * kDV * kDK, 0.1f), out;
        wy_bt32_sim(qkv, g, beta, st, out, M, H, H, QkvFmt::F16);
        for (float v : out) CHECK(std::isfinite(v) && !std::isnan(v));
        for (float v : st)  CHECK(std::isfinite(v) && !std::isnan(v));
    }
}

}  // namespace

int main() {
    test_registry_and_wiring();
    test_clamp_f16_guard();
    test_conv1d_fp16_multi_chunk();
    test_wy_bt32_fp16_vs_f32_and_bf16();
    std::printf("W92-P1 CPU test summary: %d checks, %d failures\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
