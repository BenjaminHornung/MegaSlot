// ============================================================================
// Opus 5.6 Top-12 #11 (K3): Host CPU Parity & Contract Suite (0% GPU)
// ============================================================================
// Compile & run (ASan + UBSan + -Werror):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//     -Inefon/include nefon/tests/test_opus_k3_fused_norm_wht_cpu.cpp
//     -o /tmp/test_opus_k3_k && /tmp/test_opus_k3_k
// ============================================================================

#include "nemochonk_opus_k3_fused_norm_wht.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace hf::nemochonk::opus_k3;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

double compute_rel_l2(const double* got, const double* ref, size_t n) {
    double e2 = 0.0;
    double r2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = got[i] - ref[i];
        e2 += d * d;
        r2 += ref[i] * ref[i];
    }
    return (r2 > 0.0) ? std::sqrt(e2 / r2) : std::sqrt(e2);
}

std::vector<double> unpack_to_f64(const uint16_t* data, size_t n, K3Dtype dt) {
    std::vector<double> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<double>(decode_out_elem_f32(data[i], dt));
    }
    return out;
}

std::vector<double> f32_to_f64(const std::vector<float>& v) {
    std::vector<double> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = static_cast<double>(v[i]);
    }
    return out;
}

// Direct engine wide_res_read_rmsnorm_cpu mirror (nemochonk_kernels.cu:17036).
std::vector<double> engine_wide_res_read_rmsnorm_mirror(
    const float* streams,
    const float* read_logit,
    const float* norm_w,
    int32_t M,
    int32_t D,
    int32_t R,
    float eps)
{
    std::vector<double> out(static_cast<size_t>(M) * static_cast<size_t>(D));
    std::vector<float> r(static_cast<size_t>(R));
    for (int32_t s = 0; s < R; ++s) {
        r[static_cast<size_t>(s)] = k3_sigmoid_safe(read_logit[s]);
    }
    std::vector<float> mix(static_cast<size_t>(D));
    for (int32_t m = 0; m < M; ++m) {
        const float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(R) * static_cast<size_t>(D);
        double sq = 0.0;
        for (int32_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int32_t s = 0; s < R; ++s) {
                acc += r[static_cast<size_t>(s)] * base[static_cast<size_t>(s) * static_cast<size_t>(D) + static_cast<size_t>(d)];
            }
            mix[static_cast<size_t>(d)] = acc;
            sq += static_cast<double>(acc) * static_cast<double>(acc);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + eps);
        const size_t tok = static_cast<size_t>(m) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) {
            out[tok + static_cast<size_t>(d)] =
                static_cast<double>(mix[static_cast<size_t>(d)] * inv * (norm_w ? norm_w[d] : 1.0f));
        }
    }
    return out;
}

void test_ieee_conversions() {
    // Signed zeros
    CHECK(f32_to_f16_bits_rne(0.0f) == 0x0000u);
    CHECK(f32_to_f16_bits_rne(-0.0f) == 0x8000u);
    CHECK(f32_to_bf16_bits_rne(0.0f) == 0x0000u);
    CHECK(f32_to_bf16_bits_rne(-0.0f) == 0x8000u);
    // Ones and overflow
    CHECK(f32_to_f16_bits_rne(1.0f) == 0x3C00u);
    CHECK(f32_to_f16_bits_rne(-1.0f) == 0xBC00u);
    CHECK(f32_to_f16_bits_rne(100000.0f) == 0x7C00u);
    CHECK(f32_to_f16_bits_rne(-100000.0f) == 0xFC00u);
    // Tie-to-even: 1.0 + 0.5*ULP_f16 (2^-11) -> rounds to even (1.0 == 0x3C00)
    const float f16_tie_even = 1.0f + std::ldexp(1.0f, -11);
    const float f16_tie_odd  = (1.0f + std::ldexp(1.0f, -10)) + std::ldexp(1.0f, -11);
    CHECK(f32_to_f16_bits_rne(f16_tie_even) == 0x3C00u);
    CHECK(f32_to_f16_bits_rne(f16_tie_odd) == 0x3C02u);
    // Subnormal round-trip for all finite FP16 values
    for (uint32_t h = 0; h < 0x10000u; ++h) {
        const uint16_t bits = static_cast<uint16_t>(h);
        if ((bits & 0x7C00u) == 0x7C00u) continue; // inf / nan
        const float f = f16_bits_to_f32(bits);
        CHECK(f32_to_f16_bits_rne(f) == bits);
    }
    // BF16 tie-to-even & NaN
    CHECK(f32_to_bf16_bits_rne(1.0f) == 0x3F80u);
    CHECK(f32_to_bf16_bits_rne(std::bit_cast<float>(0x3F808000u)) == 0x3F80u);
    CHECK(f32_to_bf16_bits_rne(std::bit_cast<float>(0x3F818000u)) == 0x3F82u);
    const uint16_t bf_nan = f32_to_bf16_bits_rne(std::numeric_limits<float>::quiet_NaN());
    CHECK((bf_nan & 0x7F80u) == 0x7F80u && (bf_nan & 0x007Fu) != 0u);
    std::printf("[PASS] IEEE-754 FP16/BF16 RNE conversion suite\n");
}

void test_wht128_wave32_parity_and_laws() {
    std::mt19937_64 rng(0xC0DEC0DEULL);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    double worst_rel_l2 = 0.0;
    double worst_ortho  = 0.0;
    double worst_dc     = 0.0;
    for (int trial = 0; trial < 256; ++trial) {
        float in[kWhtBlockSize];
        float out_emu[kWhtBlockSize];
        float out_inv[kWhtBlockSize];
        float out_ref_f32[kWhtBlockSize];
        double ref_f64[kWhtBlockSize];

        double sum_in = 0.0;
        double e_in   = 0.0;
        for (int i = 0; i < kWhtBlockSize; ++i) {
            in[i]          = dist(rng);
            out_ref_f32[i] = in[i];
            ref_f64[i]     = static_cast<double>(in[i]);
            sum_in += ref_f64[i];
            e_in   += ref_f64[i] * ref_f64[i];
        }
        wht128_wave32_emu_f32(out_emu, in);
        wht128_wave32_emu_f32(out_inv, out_emu);
        wht128_cpu_f32(out_ref_f32);
        wht128_cpu_f64(ref_f64);

        double emu_d[kWhtBlockSize], inv_d[kWhtBlockSize], in_d[kWhtBlockSize], rf32_d[kWhtBlockSize];
        double e_out = 0.0;
        for (int i = 0; i < kWhtBlockSize; ++i) {
            emu_d[i]  = static_cast<double>(out_emu[i]);
            inv_d[i]  = static_cast<double>(out_inv[i]);
            in_d[i]   = static_cast<double>(in[i]);
            rf32_d[i] = static_cast<double>(out_ref_f32[i]);
            e_out += emu_d[i] * emu_d[i];
        }
        worst_rel_l2 = std::max(worst_rel_l2, compute_rel_l2(emu_d, ref_f64, kWhtBlockSize));
        worst_rel_l2 = std::max(worst_rel_l2, compute_rel_l2(emu_d, rf32_d, kWhtBlockSize));
        worst_ortho  = std::max(worst_ortho, compute_rel_l2(inv_d, in_d, kWhtBlockSize));
        // Energy conservation
        const double rel_energy = std::abs(e_out - e_in) / std::max(e_in, 1e-12);
        CHECK(rel_energy < 1e-5);
        // DC identity: WHT(x)[0] == sum(x) / sqrt(128)
        const double dc_ref = sum_in * kWhtInvSqrt128D;
        worst_dc = std::max(worst_dc, std::abs(emu_d[0] - dc_ref) / std::max(std::sqrt(e_in), 1e-12));
    }

    // Constant vector identity: WHT128(c * 1) = sqrt(128) * c * e_0
    float const_in[kWhtBlockSize];
    float const_out[kWhtBlockSize];
    for (int i = 0; i < kWhtBlockSize; ++i) const_in[i] = 1.5f;
    wht128_wave32_emu_f32(const_out, const_in);
    CHECK(std::abs(const_out[0] - 1.5f * std::sqrt(128.0f)) < 1e-5f);
    for (int i = 1; i < kWhtBlockSize; ++i) CHECK(const_out[i] == 0.0f);

    CHECK(worst_rel_l2 < 1e-6);
    CHECK(worst_ortho < 1e-6);
    CHECK(worst_dc < 1e-6);
    std::printf("[PASS] WHT-128 Wave32 XOR shuffle: worst rel_l2=%.3e ortho=%.3e dc=%.3e\n",
                worst_rel_l2, worst_ortho, worst_dc);
}

void test_env_gate_and_validation() {
    hf::env::unset(kEnvGateName);
    CHECK(!opus_k3_fused_wht_enabled());

    std::vector<float> streams(4 * 128, 1.0f);
    std::vector<float> rl(4, 0.0f);
    std::vector<uint16_t> out(128, 0u);
    OpusK3Params p{};
    p.streams    = streams.data();
    p.read_logit = rl.data();
    p.x_wht_out  = out.data();
    p.M          = 1;
    p.dim        = 128;
    p.num_res    = 4;
    p.eps        = 1e-5f;

    CHECK(validate_opus_k3_params(p));
    // Default gated OFF.
    CHECK(!opus_k3_fused_wht_enabled());

    // Enabling NEFON_OPUS_K3_FUSED_WHT enables launcher gate.
    hf::env::set(kEnvGateName, "1");
    CHECK(opus_k3_fused_wht_enabled());
    CHECK(opus_k3_fused_res_rmsnorm_wht128_cpu(p));
    hf::env::set(kEnvGateName, "0");
    CHECK(!opus_k3_fused_wht_enabled());
    hf::env::unset(kEnvGateName);

    // Truthy string parsing coverage.
    CHECK(parse_env_truthy("1"));
    CHECK(parse_env_truthy("true"));
    CHECK(parse_env_truthy("TRUE"));
    CHECK(parse_env_truthy("yes"));
    CHECK(parse_env_truthy("on"));
    CHECK(!parse_env_truthy("0"));
    CHECK(!parse_env_truthy("false"));
    CHECK(!parse_env_truthy(""));
    CHECK(!parse_env_truthy(nullptr));

    // Negative validation checks.
    OpusK3Params bad = p;
    bad.streams = nullptr;
    CHECK(!validate_opus_k3_params(bad));
    bad = p; bad.read_logit = nullptr; CHECK(!validate_opus_k3_params(bad));
    bad = p; bad.x_wht_out  = nullptr; CHECK(!validate_opus_k3_params(bad));
    bad = p; bad.M = 0;                CHECK(!validate_opus_k3_params(bad));
    bad = p; bad.dim = 64;             CHECK(!validate_opus_k3_params(bad));
    bad = p; bad.dim = 192;            CHECK(!validate_opus_k3_params(bad));
    bad = p; bad.num_res = 0;          CHECK(!validate_opus_k3_params(bad));
    bad = p; bad.eps = -1e-5f;         CHECK(!validate_opus_k3_params(bad));
    bad = p; bad.eps = std::numeric_limits<float>::quiet_NaN(); CHECK(!validate_opus_k3_params(bad));
    bad = p; bad.out_dtype = K3Dtype::FP32; CHECK(!validate_opus_k3_params(bad));

    // Test MEGASLOT_* primary spelling precedence.
    hf::env::set(kEnvGateName, "0");
#if defined(_WIN32)
    _putenv_s("MEGASLOT_OPUS_K3_FUSED_WHT", "true");
#else
    setenv("MEGASLOT_OPUS_K3_FUSED_WHT", "true", 1);
#endif
    CHECK(opus_k3_fused_wht_enabled());
    hf::env::unset(kEnvGateName);

    std::printf("[PASS] Env gate (%s) & parameter validation\n", kEnvGateName);
}

void test_primary_shape_3072_r4_m512() {
    constexpr int32_t M = 512;
    constexpr int32_t D = 3072;
    constexpr int32_t R = 4;
    const size_t total_elems = static_cast<size_t>(M) * static_cast<size_t>(D);
    const size_t stream_elems = static_cast<size_t>(M) * static_cast<size_t>(R) * static_cast<size_t>(D);

    std::mt19937_64 rng(0x564B33ULL);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> streams_f32(stream_elems);
    std::vector<uint16_t> streams_f16(stream_elems);
    std::vector<uint16_t> streams_bf16(stream_elems);
    for (size_t i = 0; i < stream_elems; ++i) {
        const float v = dist(rng);
        streams_f32[i]  = v;
        streams_f16[i]  = f32_to_f16_bits_rne(v);
        streams_bf16[i] = f32_to_bf16_bits_rne(v);
    }
    // Inject a massive activation outlier (matching Opus 5.6 K3 stress test).
    streams_f32[17]  = 9000.0f;
    streams_f16[17]  = f32_to_f16_bits_rne(9000.0f);
    streams_bf16[17] = f32_to_bf16_bits_rne(9000.0f);

    std::vector<float> read_logit = { -0.7f, 0.25f, 1.15f, -0.1f };
    std::vector<float> norm_w(D);
    std::vector<uint16_t> suh_f16(D);
    for (int32_t d = 0; d < D; ++d) {
        norm_w[static_cast<size_t>(d)]  = 1.0f + 0.15f * dist(rng);
        suh_f16[static_cast<size_t>(d)] = f32_to_f16_bits_rne((rng() & 1u) ? 1.0f : -1.0f);
    }

    // 1. FP32 stream -> dual-output (FP32 x_norm + FP16 x_wht + FP32 xsum)
    std::vector<uint16_t> x_wht_f16(total_elems, 0u);
    std::vector<uint16_t> x_wht_f16_single(total_elems, 0u);
    std::vector<float> x_norm_f32(total_elems, 0.0f);
    std::vector<float> xsum_f32(static_cast<size_t>(M), 0.0f);

    OpusK3Params p_dual{};
    p_dual.streams      = streams_f32.data();
    p_dual.read_logit   = read_logit.data();
    p_dual.norm_w       = norm_w.data();
    p_dual.suh_f16      = suh_f16.data();
    p_dual.x_wht_out    = x_wht_f16.data();
    p_dual.x_norm_out   = x_norm_f32.data();
    p_dual.xsum_out     = xsum_f32.data();
    p_dual.M            = M;
    p_dual.dim          = D;
    p_dual.num_res      = R;
    p_dual.eps          = kDefaultEps;
    p_dual.stream_dtype = K3Dtype::FP32;
    p_dual.out_dtype    = K3Dtype::FP16;
    CHECK(opus_k3_fused_res_rmsnorm_wht128_cpu(p_dual));

    std::vector<double> ref_norm_f64(total_elems, 0.0);
    std::vector<double> ref_wht_f64(total_elems, 0.0);
    std::vector<double> ref_xsum_f64(static_cast<size_t>(M), 0.0);
    CHECK(opus_k3_fused_res_rmsnorm_wht128_cpu_f64_ref(
        p_dual, ref_norm_f64.data(), ref_wht_f64.data(), ref_xsum_f64.data()));

    const auto got_norm_d = f32_to_f64(x_norm_f32);
    const auto got_wht_f16_d = unpack_to_f64(x_wht_f16.data(), total_elems, K3Dtype::FP16);
    const double rel_l2_norm_f32 = compute_rel_l2(got_norm_d.data(), ref_norm_f64.data(), total_elems);
    const double rel_l2_wht_f16  = compute_rel_l2(got_wht_f16_d.data(), ref_wht_f64.data(), total_elems);

    // Also cross-check against engine's wide_res_read_rmsnorm_cpu formula!
    const auto engine_norm_d = engine_wide_res_read_rmsnorm_mirror(
        streams_f32.data(), read_logit.data(), norm_w.data(), M, D, R, kDefaultEps);
    const double rel_l2_engine = compute_rel_l2(got_norm_d.data(), engine_norm_d.data(), total_elems);

    // Single-output mode must match dual-output x_wht_f16 bit-for-bit.
    OpusK3Params p_single = p_dual;
    p_single.x_wht_out  = x_wht_f16_single.data();
    p_single.x_norm_out = nullptr;
    p_single.xsum_out   = nullptr;
    CHECK(opus_k3_fused_res_rmsnorm_wht128_cpu(p_single));
    CHECK(std::memcmp(x_wht_f16.data(), x_wht_f16_single.data(), total_elems * sizeof(uint16_t)) == 0);

    // Verify finite & bounded output (outlier check) and exact xsum vs stored FP16.
    double max_abs_wht = 0.0;
    double max_xsum_err = 0.0;
    for (int32_t m = 0; m < M; ++m) {
        double s = 0.0;
        const size_t tok = static_cast<size_t>(m) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) {
            const double v = got_wht_f16_d[tok + static_cast<size_t>(d)];
            CHECK(std::isfinite(v));
            max_abs_wht = std::max(max_abs_wht, std::abs(v));
            s += v;
        }
        max_xsum_err = std::max(max_xsum_err, std::abs(s - static_cast<double>(xsum_f32[static_cast<size_t>(m)])));
    }
    CHECK(max_abs_wht <= std::sqrt(static_cast<double>(D)) * 2.0);
    CHECK(max_xsum_err < 1e-2);
    CHECK(rel_l2_norm_f32 < 1e-6);
    CHECK(rel_l2_engine < 1e-6);
    CHECK(rel_l2_wht_f16 < 1e-3);

    // 2. FP32 stream -> BF16 x_wht
    std::vector<uint16_t> x_wht_bf16(total_elems, 0u);
    OpusK3Params p_bf16 = p_dual;
    p_bf16.x_wht_out  = x_wht_bf16.data();
    p_bf16.x_norm_out = nullptr;
    p_bf16.xsum_out   = nullptr;
    p_bf16.out_dtype  = K3Dtype::BF16;
    CHECK(opus_k3_fused_res_rmsnorm_wht128_cpu(p_bf16));
    const auto got_wht_bf16_d = unpack_to_f64(x_wht_bf16.data(), total_elems, K3Dtype::BF16);
    const double rel_l2_wht_bf16 = compute_rel_l2(got_wht_bf16_d.data(), ref_wht_f64.data(), total_elems);
    CHECK(rel_l2_wht_bf16 < 5e-3);

    // 3. FP16 stream -> FP16 x_wht
    std::vector<uint16_t> x_wht_h2h(total_elems, 0u);
    OpusK3Params p_h2h = p_dual;
    p_h2h.streams      = streams_f16.data();
    p_h2h.stream_dtype = K3Dtype::FP16;
    p_h2h.x_wht_out    = x_wht_h2h.data();
    p_h2h.x_norm_out   = nullptr;
    p_h2h.xsum_out     = nullptr;
    p_h2h.out_dtype    = K3Dtype::FP16;
    std::vector<double> ref_h2h_f64(total_elems, 0.0);
    CHECK(opus_k3_fused_res_rmsnorm_wht128_cpu(p_h2h));
    CHECK(opus_k3_fused_res_rmsnorm_wht128_cpu_f64_ref(p_h2h, nullptr, ref_h2h_f64.data()));
    const auto got_h2h_d = unpack_to_f64(x_wht_h2h.data(), total_elems, K3Dtype::FP16);
    const double rel_l2_h2h = compute_rel_l2(got_h2h_d.data(), ref_h2h_f64.data(), total_elems);
    CHECK(rel_l2_h2h < 1e-3);

    // 4. BF16 stream -> BF16 x_wht
    std::vector<uint16_t> x_wht_b2b(total_elems, 0u);
    OpusK3Params p_b2b = p_dual;
    p_b2b.streams      = streams_bf16.data();
    p_b2b.stream_dtype = K3Dtype::BF16;
    p_b2b.x_wht_out    = x_wht_b2b.data();
    p_b2b.x_norm_out   = nullptr;
    p_b2b.xsum_out     = nullptr;
    p_b2b.out_dtype    = K3Dtype::BF16;
    std::vector<double> ref_b2b_f64(total_elems, 0.0);
    CHECK(opus_k3_fused_res_rmsnorm_wht128_cpu(p_b2b));
    CHECK(opus_k3_fused_res_rmsnorm_wht128_cpu_f64_ref(p_b2b, nullptr, ref_b2b_f64.data()));
    const auto got_b2b_d = unpack_to_f64(x_wht_b2b.data(), total_elems, K3Dtype::BF16);
    const double rel_l2_b2b = compute_rel_l2(got_b2b_d.data(), ref_b2b_f64.data(), total_elems);
    CHECK(rel_l2_b2b < 5e-3);

    std::printf(
        "[PASS] dim=3072 R_RES=4 M=512 (w/ 9000.0 outlier):\n"
        "       FP32 x_norm vs f64_ref   rel_l2 = %.3e (limit < 1e-6)\n"
        "       FP32 x_norm vs engine    rel_l2 = %.3e (limit < 1e-6)\n"
        "       FP32->FP16 x_wht vs f64  rel_l2 = %.3e (limit < 1e-3)\n"
        "       FP16->FP16 x_wht vs f64  rel_l2 = %.3e (limit < 1e-3)\n"
        "       FP32->BF16 x_wht vs f64  rel_l2 = %.3e (limit < 5e-3)\n"
        "       BF16->BF16 x_wht vs f64  rel_l2 = %.3e (limit < 5e-3)\n"
        "       max|x_wht_f16|=%.3f  max|xsum_err|=%.3e\n",
        rel_l2_norm_f32, rel_l2_engine, rel_l2_wht_f16, rel_l2_h2h,
        rel_l2_wht_bf16, rel_l2_b2b, max_abs_wht, max_xsum_err);
}

void test_optional_args_and_shapes() {
    std::mt19937_64 rng(0x13579BDFULL);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    struct ShapeCase { int32_t M; int32_t D; int32_t R; bool raw_w; bool use_nw; bool use_suh; };
    const std::array<ShapeCase, 6> cases = {{
        { 3,  128, 1, false, false, false },
        { 2,  768, 3, false, true,  false },
        { 2, 1024, 4, true,  true,  true  },
        { 4, 3072, 3, false, false, true  },
        { 2, 4096, 4, false, true,  true  },
        { 2,  512, 7, true,  false, true  },
    }};

    for (const auto& c : cases) {
        const size_t s_cnt = static_cast<size_t>(c.M) * static_cast<size_t>(c.R) * static_cast<size_t>(c.D);
        const size_t o_cnt = static_cast<size_t>(c.M) * static_cast<size_t>(c.D);
        std::vector<float> streams(s_cnt);
        for (auto& x : streams) x = dist(rng);
        std::vector<float> rl(static_cast<size_t>(c.R));
        for (auto& x : rl) x = c.raw_w ? (0.2f + 0.5f * std::abs(dist(rng))) : dist(rng);
        std::vector<float> nw(static_cast<size_t>(c.D));
        for (auto& x : nw) x = 1.0f + 0.2f * dist(rng);
        std::vector<uint16_t> suh(static_cast<size_t>(c.D));
        for (auto& x : suh) x = f32_to_f16_bits_rne((rng() & 1u) ? 1.0f : -1.0f);

        std::vector<uint16_t> out(o_cnt, 0u);
        std::vector<float> xnorm(o_cnt, 0.0f);
        std::vector<double> ref_norm(o_cnt, 0.0);
        std::vector<double> ref_wht(o_cnt, 0.0);

        OpusK3Params p{};
        p.streams          = streams.data();
        p.read_logit       = rl.data();
        p.norm_w           = c.use_nw ? nw.data() : nullptr;
        p.suh_f16          = c.use_suh ? suh.data() : nullptr;
        p.x_wht_out        = out.data();
        p.x_norm_out       = xnorm.data();
        p.M                = c.M;
        p.dim              = c.D;
        p.num_res          = c.R;
        p.eps              = kDefaultEps;
        p.raw_read_weights = c.raw_w;
        CHECK(opus_k3_fused_res_rmsnorm_wht128_cpu(p));
        CHECK(opus_k3_fused_res_rmsnorm_wht128_cpu_f64_ref(p, ref_norm.data(), ref_wht.data()));

        const auto xn_d = f32_to_f64(xnorm);
        const auto xw_d = unpack_to_f64(out.data(), o_cnt, K3Dtype::FP16);
        CHECK(compute_rel_l2(xn_d.data(), ref_norm.data(), o_cnt) < 1e-6);
        CHECK(compute_rel_l2(xw_d.data(), ref_wht.data(), o_cnt) < 1e-3);
    }
    std::printf("[PASS] Optional args (norm_w=null, suh=null, raw_read_weights) & multi-shape sweep\n");
}

} // namespace

int main() {
    test_ieee_conversions();
    test_wht128_wave32_parity_and_laws();
    test_env_gate_and_validation();
    test_primary_shape_3072_r4_m512();
    test_optional_args_and_shapes();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d assertion(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL OPUS K3 CPU PARITY TESTS PASSED (0 failures)\n");
    return 0;
}
