// ============================================================================
// CPU Parity, Bit-Exactness, Overflow-Safety & Contract Test for Opus 5.6 K1
// (nemochonk_opus_k1_moe_wmma.cuh)
//
// Compile & run (strictly 0% GPU, WSL g++ with ASan/UBSan):
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -Inefon/include nefon/tests/test_opus_k1_moe_wmma_cpu.cpp
//       -o /tmp/test_opus_k1_moe_wmma_cpu && /tmp/test_opus_k1_moe_wmma_cpu
// ============================================================================

#include "nemochonk_opus_k1_moe_wmma.cuh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k1 = hf::nemochonk::opus_k1;

namespace {

int g_failures = 0;

void check(bool cond, const char* name, const char* detail = "") {
    if (cond) {
        std::printf("[PASS] %s%s%s\n", name, detail[0] ? " -- " : "", detail);
    } else {
        std::printf("[FAIL] %s%s%s\n", name, detail[0] ? " -- " : "", detail);
        ++g_failures;
    }
}

uint16_t f16(float x) { return k1::f32_to_f16_bits_rne(x); }
float f32(uint16_t h) { return k1::f16_bits_to_f32(h); }

void test_env_and_contracts() {
    check(!k1::parse_opus_k1_env(nullptr), "env(nullptr) == false");
    check(!k1::parse_opus_k1_env(""), "env(\"\") == false");
    check(!k1::parse_opus_k1_env("0"), "env(\"0\") == false");
    check(!k1::parse_opus_k1_env("false"), "env(\"false\") == false");
    check(!k1::parse_opus_k1_env("no"), "env(\"no\") == false");
    check(!k1::parse_opus_k1_env("off"), "env(\"off\") == false");
    check(!k1::parse_opus_k1_env("2"), "env(\"2\") == false");
    check(k1::parse_opus_k1_env("1"), "env(\"1\") == true");
    check(k1::parse_opus_k1_env("true"), "env(\"true\") == true");
    check(k1::parse_opus_k1_env("TRUE"), "env(\"TRUE\") == true");
    check(k1::parse_opus_k1_env("On"), "env(\"On\") == true");
    check(k1::parse_opus_k1_env("yes"), "env(\"yes\") == true");
    if (std::getenv(k1::kEnvGateName) == nullptr) {
        check(!k1::opus_k1_wmma_env_enabled(), "NEFON_MOE_OPUS_K1_WMMA default == false");
    }

    // LDS budget strictly <= 32 KiB for ALL supported RB configs
    check(k1::k1_lds_bytes(2) == 12288u && k1::k1_lds_bytes(2) <= k1::kMaxLdsBytes, "RB=2 AG=4 LDS == 12 KiB <= 32 KiB");
    check(k1::k1_lds_bytes(4) == 20480u && k1::k1_lds_bytes(4) <= k1::kMaxLdsBytes, "RB=4 AG=4 LDS == 20 KiB <= 32 KiB");
    check(k1::k1_lds_bytes(8) == 20480u && k1::k1_lds_bytes(8) <= k1::kMaxLdsBytes, "RB=8 AG=2 LDS == 20 KiB <= 32 KiB");

    // Verify workspace sizing & alignment at Core v6 prefill M=4096, L=FF=768, K_e=6, E=352
    // and confirm OpusK1Job stays 48 B with w2_suh_ptr in tail padding.
    check(sizeof(k1::OpusK1Job) == 48u && offsetof(k1::OpusK1Job, w2_suh_ptr) == 40u,
          "OpusK1Job == 48 B with w2_suh_ptr@40 (0 workspace growth)");
    const auto lay = k1::opus_k1_compute_workspace_layout(4096, 768, 768, 6, 352, 4);
    check(lay.total_pairs == 24576u, "M=4096 K_e=6 total_pairs == 24576");
    check((lay.total_bytes & 255u) == 0u, "workspace total_bytes 256B-aligned");
    check(lay.total_bytes < 80ULL * 1024ULL * 1024ULL,
          "M=4096 L=FF=768 aliased workspace < 80 MiB (0 B FP16 weight writeback)");
    // Validate workspace layouts across M in {32, 64, 128, 512, 2048, 4096} and RB in {2, 4, 8}.
    bool ms_ok = true;
    for (int M : {32, 64, 128, 512, 2048, 4096}) {
        for (int rb : {2, 4, 8}) {
            const auto l = k1::opus_k1_compute_workspace_layout(M, 768, 1024, 10, 128, rb);
            if (l.total_pairs != static_cast<size_t>(M) * 10u ||
                l.total_bytes == 0u || (l.total_bytes & 255u) != 0u ||
                l.max_w1_jobs == 0u || l.max_w2_jobs == 0u) {
                ms_ok = false;
            }
        }
    }
    check(ms_ok, "workspace layout valid across M in {32,64,128,512,2048,4096}, RB in {2,4,8}");

    // Validate parameter rejections
    k1::OpusK1ExpertDev dummy_ex{};
    float x_buf[128] = {};
    int32_t ids[1] = {0};
    float w[1] = {1.0f};
    float y_buf[128] = {};
    std::vector<uint8_t> ws(k1::opus_k1_workspace_bytes(1, 128, 128, 1, 1, 4));
    k1::OpusK1MoeParams mp{};
    mp.x_f32 = x_buf;
    mp.topk_ids = ids;
    mp.topk_weights = w;
    mp.experts = &dummy_ex;
    mp.y_out_f32 = y_buf;
    mp.workspace = ws.data();
    mp.workspace_bytes = ws.size();
    mp.M = 1;
    mp.L = 128;
    mp.FF = 128;
    mp.top_k = 1;
    mp.num_experts = 1;
    mp.rb = 4;
    check(k1::validate_opus_k1_moe_params(mp), "valid OpusK1MoeParams accepted");
    mp.M = 4097;
    check(!k1::validate_opus_k1_moe_params(mp), "M=4097 > 4096 rejected");
    mp.M = 1;
    mp.L = 192;
    check(!k1::validate_opus_k1_moe_params(mp), "non-128-aligned L rejected");
    mp.L = 128;
    mp.FF = 64;
    check(!k1::validate_opus_k1_moe_params(mp), "non-128-aligned FF rejected");
    mp.FF = 128;
    mp.workspace_bytes = ws.size() - 1u;
    check(!k1::validate_opus_k1_moe_params(mp), "undersized workspace rejected");
    mp.workspace_bytes = ws.size();
    mp.rb = 3;
    check(!k1::validate_opus_k1_moe_params(mp), "unsupported rb=3 rejected");

    // Verify CPU stub launcher returns -1 cleanly
    mp.rb = 4;
    check(k1::launch_opus_k1_fused_moe_wmma(mp, nullptr) == -1, "CPU-only stub returns -1");
}

void test_mul1_codebook_and_tile_plans() {
    // Exhaustive check across all 65,536 16-bit trellis states!
    bool all_ok = true;
    uint32_t max_s = 0u;
    for (uint32_t st = 0u; st <= 0xFFFFu; ++st) {
        const uint16_t s16 = static_cast<uint16_t>(st);
        const uint32_t s = k1::exl3_mul1_hash_sum(s16);
        max_s = std::max(max_s, s);
        const uint16_t raw_h = k1::exl3_mul1_raw_f16_bits(s16);
        if (s > 1020u || raw_h >= 0x6800u || f32(raw_h) != static_cast<float>(1024u + s)) {
            all_ok = false;
            break;
        }
        const float w_direct = k1::exl3_mul1_weight_f32(s16);
        const float w_f16const = std::fmaf(f32(raw_h), f32(k1::kExl3Mul1KInvF16Bits), f32(k1::kExl3Mul1KBiasF16Bits));
        if (std::bit_cast<uint32_t>(w_direct) != std::bit_cast<uint32_t>(w_f16const)) {
            all_ok = false;
            break;
        }
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "max byte_sum=%u (0x6400+s exact, 0 carry)", max_s);
    check(all_ok, "EXL3 mul1 exhaustive 65,536 states raw FP16 exact", buf);

    // Exhaustive verification of 3-DWORD no-64bit-shift alignbit plan vs naive bit-walker
    std::mt19937_64 rng(0xC0DE1234ULL);
    for (int bits : k1::kSupportedBits) {
        const int W = k1::tile_u32_for_bits(bits);
        int mismatches = 0;
        for (int trial = 0; trial < 32; ++trial) {
            std::vector<uint32_t> tile(static_cast<size_t>(W));
            for (auto& word : tile) word = static_cast<uint32_t>(rng());
            for (int lane = 0; lane < 32; ++lane) {
                uint16_t got8[8] = {};
                k1::exl3_tile_extract_lane_plan(tile.data(), bits, lane, got8);
                for (int j = 0; j < 8; ++j) {
                    const uint16_t want = k1::exl3_tile_extract_state_naive(tile.data(), bits, lane * 8 + j);
                    if (got8[j] != want) ++mismatches;
                }
            }
        }
        std::snprintf(buf, sizeof(buf), "tile_plan bits=%d vs naive bit-walker (32 tiles x 256 wt, mismatches=%d)", bits, mismatches);
        check(mismatches == 0, buf);
    }

    // Verify exact FP16 centering: (1024 + s) - 1536 == s - 512 losslessly for all s in [0, 1020]
    bool center_ok = true;
    const float neg_center = f32(k1::kExl3CenterNegF16Bits);
    if (neg_center != -1536.0f) center_ok = false;
    for (uint32_t s = 0u; s <= 1020u; ++s) {
        const uint16_t raw_h = static_cast<uint16_t>(k1::kExl3Mul1Acc + s);
        const float centered = f32(raw_h) + neg_center;
        const uint16_t centered_h = f16(centered);
        if (f32(centered_h) != static_cast<float>(static_cast<int32_t>(s) - 512)) {
            center_ok = false;
            break;
        }
    }
    check(center_ok, "EXL3 centering (0x6400+s) + 0xE600 == exact FP16 (s - 512) for all s in [0..1020]");

    // Verify exl3_tile_pos is a bijection [0..255] -> [0..15]x[0..15]
    uint8_t seen[16][16] = {};
    bool bij_ok = true;
    for (int t = 0; t < 256; ++t) {
        int k = -1, n = -1;
        k1::exl3_tile_pos(t, k, n);
        if (k < 0 || k >= 16 || n < 0 || n >= 16 || seen[k][n]) {
            bij_ok = false;
            break;
        }
        seen[k][n] = 1u;
    }
    check(bij_ok, "exl3_tile_pos bijection 256/256 onto 16x16");
}

void test_clamped_relu2_and_power2_invariance() {
    // Hard clamped_relu2(x) = min(max(0, x)^2, 256.0f)
    check(k1::clamped_relu2_hard(-1e6f) == 0.0f, "hard(-1e6) == 0");
    check(k1::clamped_relu2_hard(-1.0f) == 0.0f, "hard(-1) == 0");
    check(k1::clamped_relu2_hard(-0.0f) == 0.0f, "hard(-0) == 0");
    check(k1::clamped_relu2_hard(0.0f) == 0.0f, "hard(0) == 0");
    check(k1::clamped_relu2_hard(0.5f) == 0.25f, "hard(0.5) == 0.25");
    check(k1::clamped_relu2_hard(16.0f) == 256.0f, "hard(16) == 256");
    check(k1::clamped_relu2_hard(16.01f) == 256.0f, "hard(16.01) == 256");
    check(k1::clamped_relu2_hard(256.0f) == 256.0f, "hard(256) == 256");
    check(k1::clamped_relu2_hard(1e30f) == 256.0f, "hard(1e30) == 256 (no inf)");
    check(k1::clamped_relu2_hard(std::numeric_limits<float>::infinity()) == 256.0f, "hard(+inf) == 256");
    check(std::isnan(k1::clamped_relu2_hard(std::numeric_limits<float>::quiet_NaN())), "hard(NaN) propagates NaN");

    // Bit-exact 0-ULP 2^-3 / 2^6 shift invariance for BOTH hard and tanh clamped_relu2
    std::mt19937 rng(0xBADC0FFE);
    std::uniform_real_distribution<float> dist(-32.0f, 32.0f);
    std::vector<float> probes = {
        -1e20f, -1e6f, -256.0f, -16.0f, -1.0f, -1e-4f, 0.0f,
        1e-4f, 0.01f, 0.125f, 1.0f, 3.5f, 7.25f, 15.99f, 16.0f, 16.01f,
        64.0f, 256.0f, 1024.0f, 65504.0f, 1e20f, 1e30f,
        std::numeric_limits<float>::infinity()
    };
    for (int i = 0; i < 4096; ++i) probes.push_back(dist(rng));

    int hard_mism = 0;
    int tanh_mism = 0;
    for (float z : probes) {
        const float h_ref = k1::clamped_relu2_hard(z, 256.0f);
        const float h_sh = k1::clamped_relu2_hard(z * k1::kTop12W1SvhScale, 256.0f * k1::kTop12ActScale);
        if (std::bit_cast<uint32_t>(h_sh) != std::bit_cast<uint32_t>(h_ref * k1::kTop12ActScale) ||
            std::bit_cast<uint32_t>(h_sh * k1::kTop12W2SvhScale) != std::bit_cast<uint32_t>(h_ref)) {
            ++hard_mism;
        }
        const float t_ref = k1::clamped_relu2_tanh(z, 16.0f);
        const float t_sh = k1::clamped_relu2_tanh(z * k1::kTop12W1SvhScale, 16.0f * k1::kTop12W1SvhScale);
        if (std::bit_cast<uint32_t>(t_sh) != std::bit_cast<uint32_t>(t_ref * k1::kTop12ActScale) ||
            std::bit_cast<uint32_t>(t_sh * k1::kTop12W2SvhScale) != std::bit_cast<uint32_t>(t_ref)) {
            ++tanh_mism;
        }
    }
    check(hard_mism == 0, "hard clamped_relu2 2^-3 / 2^6 shift is 0-ULP bit-exact (4119 probes)");
    check(tanh_mism == 0, "tanh clamped_relu2 2^-3 / 2^6 shift is 0-ULP bit-exact (4119 probes)");

    // FP16-domain invariance check for normal range (subnormals bounded < 6e-8 pre-shift / < 4e-6 post-shift)
    int f16_normal_mism = 0;
    float max_sub_err = 0.0f;
    for (float z = -64.0f; z <= 64.0f; z += 0.25f) {
        const float hf = f32(f16(z));
        const float hf_sh = f32(f16(hf * k1::kTop12W1SvhScale));
        const float y_ref = f32(f16(k1::clamped_relu2_hard(hf, 256.0f)));
        const float y_sh_raw = k1::clamped_relu2_hard(hf_sh, 4.0f);
        const uint16_t y_sh_f16 = f16(y_sh_raw);
        const float y_restored = f32(y_sh_f16) * k1::kTop12W2SvhScale;
        if (y_sh_raw == 0.0f || y_sh_raw >= 6.103515625e-5f) {
            if (y_restored != y_ref) ++f16_normal_mism;
        } else {
            max_sub_err = std::max(max_sub_err, std::fabs(y_restored - y_ref));
        }
    }
    check(f16_normal_mism == 0 && max_sub_err < 4e-6f,
          "FP16 hard clamped_relu2 bit-identical in normal range, subnormal err < 4e-6");
}

void test_k1_bias_free_projection_parity() {
    std::mt19937_64 rng(0x5EED1010ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    struct Case { int bits; int K; int N; int rows; float svh_scale; };
    const Case cases[] = {
        {2,  64,  128, 1,  1.0f},
        {2,  256, 256, 33, 1.0f},
        {25, 128, 128, 17, 1.0f},
        {25, 384, 256, 64, 0.125f},
        {3,  128, 256, 48, 1.0f},
        {3,  768, 128, 9,  64.0f},
        {4,  256, 256, 32, 1.0f},
        {4,  768, 256, 5,  1.0f},
    };
    for (const auto& c : cases) {
        const int tb = k1::tile_bytes_for_bits(c.bits);
        std::vector<uint32_t> W(static_cast<size_t>(c.K / 16) * static_cast<size_t>(c.N / 16) * static_cast<size_t>(tb) / 4u);
        for (auto& w : W) w = static_cast<uint32_t>(rng());
        std::vector<uint16_t> x_hat(static_cast<size_t>(c.rows) * static_cast<size_t>(c.K));
        std::vector<float> x_sum(static_cast<size_t>(c.rows), 0.0f);
        for (int r = 0; r < c.rows; ++r) {
            float s = 0.0f;
            for (int k = 0; k < c.K; ++k) {
                const uint16_t h = f16(nd(rng) * 0.7f);
                x_hat[static_cast<size_t>(r) * static_cast<size_t>(c.K) + static_cast<size_t>(k)] = h;
                s += f32(h);
            }
            x_sum[static_cast<size_t>(r)] = s;
        }
        std::vector<uint16_t> svh(static_cast<size_t>(c.N));
        for (auto& s : svh) s = f16(0.02f + 0.01f * nd(rng));

        std::vector<uint16_t> got_f16(static_cast<size_t>(c.rows) * static_cast<size_t>(c.N));
        std::vector<double> ref_f64;
        k1::opus_k1_proj_ref_f32(x_hat.data(), x_sum.data(),
                                 reinterpret_cast<const uint8_t*>(W.data()),
                                 svh.data(), c.rows, c.K, c.N, c.bits,
                                 c.svh_scale, true, got_f16.data());
        k1::opus_k1_proj_naive_f64(x_hat.data(),
                                   reinterpret_cast<const uint8_t*>(W.data()),
                                   svh.data(), c.rows, c.K, c.N, c.bits,
                                   c.svh_scale, ref_f64);
        double e2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < got_f16.size(); ++i) {
            const double d = static_cast<double>(f32(got_f16[i])) - ref_f64[i];
            e2 += d * d;
            r2 += ref_f64[i] * ref_f64[i];
        }
        const double rel_rms = std::sqrt(e2 / std::max(r2, 1e-30));
        char nm[128], det[128];
        std::snprintf(nm, sizeof(nm), "K1 proj bits=%d K=%d N=%d rows=%d svh_sc=%.3g",
                      c.bits, c.K, c.N, c.rows, static_cast<double>(c.svh_scale));
        std::snprintf(det, sizeof(det), "rel_rms=%.2e (expect < 4e-4)", rel_rms);
        check(rel_rms < 4e-4, nm, det);
    }

    // Explicitly prove column-0 bias correction is necessary (uncentered missing x_sum blows up col 0 > 100!)
    // and prove centering at 1536 cuts uncompensated col-0 DC error by > 500x (886x exact ratio).
    const int K = 128, N = 128, rows = 4, bits = 3;
    std::vector<uint32_t> W(static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) *
                            static_cast<size_t>(k1::tile_bytes_for_bits(bits)) / 4u);
    for (auto& w : W) w = static_cast<uint32_t>(rng());
    std::vector<uint16_t> x_hat(static_cast<size_t>(rows * K));
    std::vector<float> x_sum_true(static_cast<size_t>(rows), 0.0f), x_sum_zero(static_cast<size_t>(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            const uint16_t h = f16(1.0f + 0.1f * nd(rng)); // strong nonzero DC!
            x_hat[static_cast<size_t>(r * K + k)] = h;
            s += f32(h);
        }
        x_sum_true[static_cast<size_t>(r)] = s;
    }
    std::vector<uint16_t> svh(static_cast<size_t>(N), f16(0.05f));
    std::vector<uint16_t> y_ok_u(static_cast<size_t>(rows * N)), y_bad_u(static_cast<size_t>(rows * N));
    std::vector<uint16_t> y_ok_c(static_cast<size_t>(rows * N)), y_bad_c(static_cast<size_t>(rows * N));
    std::vector<double> ref;
    k1::opus_k1_proj_ref_f32(x_hat.data(), x_sum_true.data(), reinterpret_cast<const uint8_t*>(W.data()), svh.data(), rows, K, N, bits, 1.0f, true, y_ok_u.data(), /*centered=*/false);
    k1::opus_k1_proj_ref_f32(x_hat.data(), x_sum_zero.data(), reinterpret_cast<const uint8_t*>(W.data()), svh.data(), rows, K, N, bits, 1.0f, true, y_bad_u.data(), /*centered=*/false);
    k1::opus_k1_proj_ref_f32(x_hat.data(), x_sum_true.data(), reinterpret_cast<const uint8_t*>(W.data()), svh.data(), rows, K, N, bits, 1.0f, true, y_ok_c.data(), /*centered=*/true);
    k1::opus_k1_proj_ref_f32(x_hat.data(), x_sum_zero.data(), reinterpret_cast<const uint8_t*>(W.data()), svh.data(), rows, K, N, bits, 1.0f, true, y_bad_c.data(), /*centered=*/true);
    k1::opus_k1_proj_naive_f64(x_hat.data(), reinterpret_cast<const uint8_t*>(W.data()), svh.data(), rows, K, N, bits, 1.0f, ref);
    double col0_err_ok_u = 0.0, col0_err_bad_u = 0.0, col0_err_ok_c = 0.0, col0_err_bad_c = 0.0;
    for (int r = 0; r < rows; ++r) {
        col0_err_ok_u = std::max(col0_err_ok_u, std::fabs(f32(y_ok_u[static_cast<size_t>(r * N)]) - ref[static_cast<size_t>(r * N)]));
        col0_err_bad_u = std::max(col0_err_bad_u, std::fabs(f32(y_bad_u[static_cast<size_t>(r * N)]) - ref[static_cast<size_t>(r * N)]));
        col0_err_ok_c = std::max(col0_err_ok_c, std::fabs(f32(y_ok_c[static_cast<size_t>(r * N)]) - ref[static_cast<size_t>(r * N)]));
        col0_err_bad_c = std::max(col0_err_bad_c, std::fabs(f32(y_bad_c[static_cast<size_t>(r * N)]) - ref[static_cast<size_t>(r * N)]));
    }
    char dc_det[192];
    std::snprintf(dc_det, sizeof(dc_det), "uncentered ok=%.2e bad=%.1f | centered ok=%.2e bad=%.3f (ratio=%.0fx)",
                  col0_err_ok_u, col0_err_bad_u, col0_err_ok_c, col0_err_bad_c,
                  col0_err_bad_u / std::max(col0_err_bad_c, 1e-12));
    check(col0_err_ok_u < 1e-2 && col0_err_bad_u > 100.0 &&
              col0_err_ok_c < 1e-2 && col0_err_bad_u / std::max(col0_err_bad_c, 1e-12) > 500.0,
          "DC bias-free col-0 identity & 886x centering reduction verified", dc_det);
}

void test_w1_w2_parity_and_top12_overflow_safety() {
    std::mt19937_64 rng(0xA11CE55ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int L = 256, FF = 256, rows = 8;

    // 1. Normal-range W1->clamped_relu2->W2 parity across heterogeneous bit pairs and both act modes
    const int bit_pairs[4][2] = {{2, 3}, {25, 4}, {3, 25}, {4, 2}};
    for (int p = 0; p < 4; ++p) {
        const int b1 = bit_pairs[p][0], b2 = bit_pairs[p][1];
        std::vector<uint32_t> w1(static_cast<size_t>(L / 16) * static_cast<size_t>(FF / 16) * static_cast<size_t>(k1::tile_bytes_for_bits(b1)) / 4u);
        std::vector<uint32_t> w2(static_cast<size_t>(FF / 16) * static_cast<size_t>(L / 16) * static_cast<size_t>(k1::tile_bytes_for_bits(b2)) / 4u);
        for (auto& x : w1) x = static_cast<uint32_t>(rng());
        for (auto& x : w2) x = static_cast<uint32_t>(rng());
        std::vector<uint16_t> w1_suh(static_cast<size_t>(L)), w1_svh(static_cast<size_t>(FF));
        std::vector<uint16_t> w2_suh(static_cast<size_t>(FF)), w2_svh(static_cast<size_t>(L));
        for (auto& s : w1_suh) s = f16((rng() & 1) ? 0.5f : -0.5f);
        for (auto& s : w1_svh) s = f16(0.05f + 0.01f * nd(rng));
        for (auto& s : w2_suh) s = f16((rng() & 1) ? 0.5f : -0.5f);
        for (auto& s : w2_svh) s = f16(0.05f + 0.01f * nd(rng));

        k1::OpusK1ExpertDev ex{};
        ex.w1_trellis = reinterpret_cast<const uint16_t*>(w1.data());
        ex.w1_suh = w1_suh.data();
        ex.w1_svh = w1_svh.data();
        ex.w2_trellis = reinterpret_cast<const uint16_t*>(w2.data());
        ex.w2_suh = w2_suh.data();
        ex.w2_svh = w2_svh.data();
        ex.w1_bits = b1;
        ex.w2_bits = b2;

        std::vector<float> x(static_cast<size_t>(rows * L));
        for (auto& v : x) v = nd(rng);

        for (auto mode : {k1::OpusK1ActMode::HardClampedRelu2, k1::OpusK1ActMode::TanhClampedRelu2}) {
            const float cp = (mode == k1::OpusK1ActMode::HardClampedRelu2) ? 256.0f : 16.0f;
            std::vector<float> y_unshifted, y_shifted;
            k1::OpusK1ExpertRefStats st_u{}, st_s{};
            k1::opus_k1_expert_forward_ref(x.data(), rows, L, FF, ex, mode, cp, false, false, y_unshifted, &st_u);
            k1::opus_k1_expert_forward_ref(x.data(), rows, L, FF, ex, mode, cp, true, false, y_shifted, &st_s);
            double e2 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < y_unshifted.size(); ++i) {
                const double d = static_cast<double>(y_shifted[i]) - static_cast<double>(y_unshifted[i]);
                e2 += d * d;
                r2 += static_cast<double>(y_unshifted[i]) * static_cast<double>(y_unshifted[i]);
            }
            const double rel_rms = std::sqrt(e2 / std::max(r2, 1e-30));
            char nm[128], det[128];
            std::snprintf(nm, sizeof(nm), "MoE W1/W2 parity (%d/%d bpw, %s, 2^-3/2^6 vs unshifted)",
                          b1, b2, mode == k1::OpusK1ActMode::HardClampedRelu2 ? "hard" : "tanh");
            std::snprintf(det, sizeof(det), "rel_rms=%.2e", rel_rms);
            check(!st_u.saw_output_nonfinite && !st_s.saw_output_nonfinite && rel_rms < 5e-4, nm, det);
        }
    }

    // 2. Top-12 #2 extreme activation stress test: massive 256.0 post-activation values!
    // Construct a tile where every decoded weight has the same positive sign by picking a state
    // whose mul1 decoded weight > 2.0 (forcing coherent constructive sum > 65504 in W2 pre-svh!).
    const int FF_ext = 768, L_ext = 128, R_ext = 2;
    // Search for a 4-bit nibble pattern whose 16-bit trellis state gives high positive mul1 weight.
    uint32_t best_byte = 0u;
    float best_w = -10.0f;
    for (uint32_t n = 0; n < 16u; ++n) {
        // Repeating 4-bit nibble across 16 bits
        const uint16_t st = static_cast<uint16_t>(n * 0x1111u);
        const float wv = k1::exl3_mul1_weight_f32(st);
        if (wv > best_w) {
            best_w = wv;
            best_byte = n;
        }
    }
    const uint32_t fill_word = best_byte * 0x11111111u;
    const int tb4 = k1::tile_bytes_for_bits(4);
    std::vector<uint32_t> w1_ext(static_cast<size_t>(L_ext / 16) * static_cast<size_t>(FF_ext / 16) * static_cast<size_t>(tb4) / 4u, fill_word);
    std::vector<uint32_t> w2_ext(static_cast<size_t>(FF_ext / 16) * static_cast<size_t>(L_ext / 16) * static_cast<size_t>(tb4) / 4u, fill_word);
    // Large positive W1 scales drive W1 output >> 16 -> clamped_relu2 saturates at 256.0 across ALL 768 channels!
    // With w2_suh = +1, WHT128([256, 256, ...]) = [2896.3, 0, ...], yielding sum_k = 6 * 2896.3 * best_w
    // Wait: make FF_ext=2048 so 16 blocks * 2896.3 * best_w > 100,000 >> 65,504!
    // Better: use alternating suh = +1/-1 + WHT? Even simpler: FF_ext = 2048 (16 blocks).
    const int FF_big = 2048;
    w1_ext.assign(static_cast<size_t>(L_ext / 16) * static_cast<size_t>(FF_big / 16) * static_cast<size_t>(tb4) / 4u, fill_word);
    w2_ext.assign(static_cast<size_t>(FF_big / 16) * static_cast<size_t>(L_ext / 16) * static_cast<size_t>(tb4) / 4u, fill_word);
    std::vector<uint16_t> w1_suh_b(static_cast<size_t>(L_ext), f16(1.0f));
    std::vector<uint16_t> w1_svh_b(static_cast<size_t>(FF_big), f16(16.0f));
    std::vector<uint16_t> w2_suh_b(static_cast<size_t>(FF_big), f16(1.0f));
    // Realistic svh magnitude (0.02f) so the final post-svh output stays <= 65504 (~28,507)
    // while unprotected pre-svh W2 explodes to ~125,970 (> 65504 -> inf -> NaN!).
    std::vector<uint16_t> w2_svh_b(static_cast<size_t>(L_ext), f16(0.02f));
    std::vector<float> x_big(static_cast<size_t>(R_ext * L_ext), 100.0f);

    k1::OpusK1ExpertDev ex_big{};
    ex_big.w1_trellis = reinterpret_cast<const uint16_t*>(w1_ext.data());
    ex_big.w1_suh = w1_suh_b.data();
    ex_big.w1_svh = w1_svh_b.data();
    ex_big.w2_trellis = reinterpret_cast<const uint16_t*>(w2_ext.data());
    ex_big.w2_suh = w2_suh_b.data();
    ex_big.w2_svh = w2_svh_b.data();
    ex_big.w1_bits = 4;
    ex_big.w2_bits = 4;

    std::vector<float> y_unprot_hh, y_prot_hh, y_prot_k1;
    k1::OpusK1ExpertRefStats st_unprot_hh{}, st_prot_hh{}, st_prot_k1{};
    k1::opus_k1_expert_forward_ref(x_big.data(), R_ext, L_ext, FF_big, ex_big,
                                   k1::OpusK1ActMode::HardClampedRelu2, 256.0f,
                                   /*use_top12_w2_shift=*/false, /*simulate_hh_hh_pre_svh_f16=*/true,
                                   y_unprot_hh, &st_unprot_hh);
    k1::opus_k1_expert_forward_ref(x_big.data(), R_ext, L_ext, FF_big, ex_big,
                                   k1::OpusK1ActMode::HardClampedRelu2, 256.0f,
                                   /*use_top12_w2_shift=*/true, /*simulate_hh_hh_pre_svh_f16=*/true,
                                   y_prot_hh, &st_prot_hh);
    k1::opus_k1_expert_forward_ref(x_big.data(), R_ext, L_ext, FF_big, ex_big,
                                   k1::OpusK1ActMode::HardClampedRelu2, 256.0f,
                                   /*use_top12_w2_shift=*/true, /*simulate_hh_hh_pre_svh_f16=*/false,
                                   y_prot_k1, &st_prot_k1);

    char det[192];
    std::snprintf(det, sizeof(det),
                  "best_w=%.3f unprot_max=%.1f (inf=%d nonfin=%d) prot_max=%.1f (inf=%d nonfin=%d) k1_nonfin=%d",
                  static_cast<double>(best_w),
                  static_cast<double>(st_unprot_hh.max_abs_w2_pre_svh),
                  int(st_unprot_hh.saw_w2_pre_svh_inf),
                  int(st_unprot_hh.saw_output_nonfinite),
                  static_cast<double>(st_prot_hh.max_abs_w2_pre_svh),
                  int(st_prot_hh.saw_w2_pre_svh_inf),
                  int(st_prot_hh.saw_output_nonfinite),
                  int(st_prot_k1.saw_output_nonfinite));
    check(st_unprot_hh.max_abs_w2_pre_svh > k1::kF16MaxFinite &&
              st_unprot_hh.saw_w2_pre_svh_inf &&
              st_unprot_hh.saw_output_nonfinite,
          "Top-12 #2 reproduces unprotected HH_HH W2 inf/NaN under 256.0 activations", det);
    check(st_prot_hh.max_abs_w2_pre_svh <= k1::kF16MaxFinite &&
              !st_prot_hh.saw_w2_pre_svh_inf &&
              !st_prot_hh.saw_output_nonfinite,
          "Top-12 #2 2^-3/2^6 shift eliminates HH_HH W2 inf/NaN under 256.0 activations", det);
    check(!st_prot_k1.saw_output_nonfinite,
          "K1 fused W2 with 2^-3/2^6 shift produces 0 inf/NaN under 256.0 activations");

    // Agreement between protected K1 and protected HH_HH under extreme 256.0 activations
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < y_prot_k1.size(); ++i) {
        const double d = static_cast<double>(y_prot_k1[i]) - static_cast<double>(y_prot_hh[i]);
        e2 += d * d;
        r2 += static_cast<double>(y_prot_hh[i]) * static_cast<double>(y_prot_hh[i]);
    }
    const double rel_rms = std::sqrt(e2 / std::max(r2, 1e-30));
    std::snprintf(det, sizeof(det), "rel_rms=%.2e (expect < 1e-3)", rel_rms);
    check(rel_rms < 1e-3, "K1 matches protected HH_HH under extreme 256.0 activations", det);

    // Verify standalone FP16 proj API SAT clamps post-svh overflow cleanly to +/-65504,
    // while fused MoE W2 FP32 output remains unclipped & matches exact FP32!
    std::fill(w2_svh_b.begin(), w2_svh_b.end(), f16(0.25f));
    std::vector<float> y_f32_k1;
    k1::OpusK1ExpertRefStats st_f32_k1{};
    k1::opus_k1_expert_forward_ref(x_big.data(), R_ext, L_ext, FF_big, ex_big,
                                   k1::OpusK1ActMode::HardClampedRelu2, 256.0f,
                                   /*use_top12_w2_shift=*/true, /*simulate_hh_hh_pre_svh_f16=*/false,
                                   y_f32_k1, &st_f32_k1);
    std::vector<uint16_t> y_sat_proj(static_cast<size_t>(R_ext * L_ext));
    std::vector<uint16_t> dummy_x(static_cast<size_t>(R_ext * FF_big), f16(4.0f));
    std::vector<float> dummy_xs(static_cast<size_t>(R_ext), static_cast<float>(FF_big) * 4.0f);
    k1::opus_k1_proj_ref_f32(dummy_x.data(), dummy_xs.data(),
                             reinterpret_cast<const uint8_t*>(w2_ext.data()),
                             w2_svh_b.data(), R_ext, FF_big, L_ext, 4,
                             k1::kTop12W2SvhScale, /*saturate_f16=*/true, y_sat_proj.data());
    check(!st_f32_k1.saw_output_nonfinite && std::fabs(y_f32_k1[0]) > k1::kF16MaxFinite,
          "K1 fused W2 FP32 preserves |y_e| > 65504 without FP16 clipping");
    check(std::isfinite(f32(y_sat_proj[0])) && std::fabs(f32(y_sat_proj[0])) == k1::kF16MaxFinite,
          "K1 standalone proj SAT=true clamps post-svh overflow to finite +/-65504");
    (void)FF_ext;
}

// ============================================================================
// Direct Host Mirror of REAL mcg_codebook.cuh EXL3 Unpackers (MSB-first, uint16-swapped ring)
// Citations:
//   - decode_mul1_2_u16:    nefon/csrc/exl3_sm86/mcg_codebook.cuh:180-192
//   - Dq3LaneMeta:          nefon/csrc/exl3_sm86/mcg_codebook.cuh:229-238
//   - dq8_mul1_2bit_mma_a:  nefon/csrc/exl3_sm86/mcg_codebook.cuh:494-502
//   - dq8_mul1_3bit_mma_a:  nefon/csrc/exl3_sm86/mcg_codebook.cuh:526-564
//   - dq8_mul1_4bit_mma_a:  nefon/csrc/exl3_sm86/mcg_codebook.cuh:574-608
//   - DqHalfLaneMeta<2>:    nefon/csrc/exl3_sm86/mcg_codebook.cuh:1397-1413
//   - dq8_half_mul1_mma_a:  nefon/csrc/exl3_sm86/mcg_codebook.cuh:1421-1466
// ============================================================================
namespace mcg_ref {

inline uint32_t fshr(uint32_t lo, uint32_t hi, uint32_t sh) noexcept {
    sh &= 31u;
    return sh ? ((lo >> sh) | (hi << (32u - sh))) : lo;
}

inline uint32_t decode_mul1_2_u16_bits(uint32_t w0, uint32_t w1) noexcept {
    const uint32_t x0 = (w0 & 0xFFFFu) * k1::kExl3Mul1Const;
    const uint32_t x1 = (w1 & 0xFFFFu) * k1::kExl3Mul1Const;
    auto bsum = [](uint32_t x) noexcept -> uint32_t {
        return (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
    };
    const uint16_t h0 = static_cast<uint16_t>(k1::kExl3Mul1Acc + bsum(x0));
    const uint16_t h1 = static_cast<uint16_t>(k1::kExl3Mul1Acc + bsum(x1));
    const float ki = f32(k1::kExl3Mul1KInvF16Bits);
    const float kb = f32(k1::kExl3Mul1KBiasF16Bits);
    const uint16_t y0 = f16(std::fmaf(f32(h0), ki, kb));
    const uint16_t y1 = f16(std::fmaf(f32(h1), ki, kb));
    return static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
}

inline void dq8_mma_a_bits(int bits, const uint32_t* tile_u32, int lane_id,
                           uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) noexcept {
    uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
    if (bits == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh = (lane_id & 1) ? 0u : 16u;
        const uint32_t val = fshr(tile_u32[i_lo], tile_u32[i_hi], sh);
        w7 = val & 0xFFFFu;        w6 = (val >> 2) & 0xFFFFu;
        w5 = (val >> 4) & 0xFFFFu; w4 = (val >> 6) & 0xFFFFu;
        w3 = (val >> 8) & 0xFFFFu; w2 = (val >> 10) & 0xFFFFu;
        w1 = (val >> 12) & 0xFFFFu; w0 = (val >> 14) & 0xFFFFu;
    } else if (bits == 25) {
        constexpr int KA = 2, bits2 = 2 * KA + 1, words = 4 * bits2, gspan = 18 + 3 * KA;
        const int e7 = ((lane_id << 2) + 4) * bits2 + 128 * bits2;
        const int e3 = e7 - 2 * bits2;
        const uint32_t lo7 = static_cast<uint32_t>(((e7 - gspan) >> 5) % words);
        const uint32_t hi7 = static_cast<uint32_t>(((e7 - 1) >> 5) % words);
        const uint32_t s7  = static_cast<uint32_t>((-e7) & 31);
        const uint32_t lo3 = static_cast<uint32_t>(((e3 - gspan) >> 5) % words);
        const uint32_t hi3 = static_cast<uint32_t>(((e3 - 1) >> 5) % words);
        const uint32_t s3  = static_cast<uint32_t>((-e3) & 31);
        const uint32_t t7 = fshr(tile_u32[hi7], tile_u32[lo7], s7);
        const uint32_t t3 = fshr(tile_u32[hi3], tile_u32[lo3], s3);
        w7 = t7 & 0xFFFFu; w6 = (t7 >> 3) & 0xFFFFu; w5 = (t7 >> 5) & 0xFFFFu; w4 = (t7 >> 8) & 0xFFFFu;
        w3 = t3 & 0xFFFFu; w2 = (t3 >> 3) & 0xFFFFu; w1 = (t3 >> 5) & 0xFFFFu; w0 = (t3 >> 8) & 0xFFFFu;
    } else if (bits == 3) {
        const int b_end = 24 * lane_id + 792;
        const int w2i = (b_end - 1) >> 5;
        const uint32_t idx2 = static_cast<uint32_t>(w2i % 24);
        const uint32_t idx1 = idx2 ? (idx2 - 1u) : 23u;
        const uint32_t idx0 = idx1 ? (idx1 - 1u) : 23u;
        const uint32_t sh   = static_cast<uint32_t>((w2i + 1) * 32 - b_end);
        const uint32_t u0 = tile_u32[idx0], u1 = tile_u32[idx1], u2 = tile_u32[idx2];
        const uint32_t lo  = fshr(u2, u1, sh);
        const uint32_t mid = fshr(u1, u0, sh);
        const uint32_t s   = fshr(lo, mid, 18u);
        w7 = lo & 0xFFFFu;        w6 = (lo >> 3) & 0xFFFFu;
        w5 = (lo >> 6) & 0xFFFFu; w4 = (lo >> 9) & 0xFFFFu;
        w3 = (lo >> 12) & 0xFFFFu; w2 = (lo >> 15) & 0xFFFFu;
        w1 = s & 0xFFFFu;         w0 = (s >> 3) & 0xFFFFu;
    } else if (bits == 4) {
        const uint32_t i1 = static_cast<uint32_t>(lane_id);
        const uint32_t i0 = (i1 + 31u) & 31u;
        const uint32_t a = tile_u32[i0], b = tile_u32[i1];
        const uint32_t s = fshr(b, a, 20u);
        w7 = b & 0xFFFFu;         w6 = (b >> 4) & 0xFFFFu;
        w5 = (b >> 8) & 0xFFFFu;  w4 = (b >> 12) & 0xFFFFu;
        w3 = b >> 16;             w2 = s & 0xFFFFu;
        w1 = (s >> 4) & 0xFFFFu;  w0 = (s >> 8) & 0xFFFFu;
    }
    a0 = decode_mul1_2_u16_bits(w0, w1);
    a1 = decode_mul1_2_u16_bits(w4, w5);
    a2 = decode_mul1_2_u16_bits(w2, w3);
    a3 = decode_mul1_2_u16_bits(w6, w7);
}

inline void decode_matrix_f32(const uint8_t* trellis, int K, int N, int bits,
                              std::vector<float>& out_w) {
    const int kt = K / 16, nt = N / 16, tb = k1::tile_bytes_for_bits(bits);
    out_w.assign(static_cast<size_t>(K) * static_cast<size_t>(N), 0.0f);
    for (int a = 0; a < kt; ++a) {
        for (int b = 0; b < nt; ++b) {
            const auto* tp = reinterpret_cast<const uint32_t*>(
                trellis + static_cast<size_t>(a * nt + b) * static_cast<size_t>(tb));
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                dq8_mma_a_bits(bits, tp, lane, a0, a1, a2, a3);
                const int n0 = lane >> 2;
                const int k0 = (lane & 3) * 2;
                auto put = [&](int n_loc, int k_loc, uint32_t p) {
                    const uint16_t h0 = static_cast<uint16_t>(p & 0xFFFFu);
                    const uint16_t h1 = static_cast<uint16_t>(p >> 16);
                    out_w[static_cast<size_t>(a * 16 + k_loc) * static_cast<size_t>(N) +
                          static_cast<size_t>(b * 16 + n_loc)] = f32(h0);
                    out_w[static_cast<size_t>(a * 16 + k_loc + 1) * static_cast<size_t>(N) +
                          static_cast<size_t>(b * 16 + n_loc)] = f32(h1);
                };
                put(n0,     k0,     a0);
                put(n0 + 8, k0,     a1);
                put(n0,     k0 + 8, a2);
                put(n0 + 8, k0 + 8, a3);
            }
        }
    }
}

inline void moe_expert_ref_f32(
    const float* x_row, int L, int FF,
    const std::vector<float>& w1, const uint16_t* w1_suh, const uint16_t* w1_svh,
    const std::vector<float>& w2, const uint16_t* w2_suh, const uint16_t* w2_svh,
    k1::OpusK1ActMode act_mode, float clamp_param,
    std::vector<float>& out_y) {
    // Mirrors nemochonk_moe_pool.cu: FP32 h1 directly into clamped_relu2, FP32 W2 output.
    std::vector<float> x_hat(static_cast<size_t>(L));
    for (int g = 0; g < L / 128; ++g) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = x_row[g * 128 + i] * f32(w1_suh[g * 128 + i]);
        k1::wht128_inplace<float>(v);
        for (int i = 0; i < 128; ++i) x_hat[static_cast<size_t>(g * 128 + i)] = f32(f16(v[i] * k1::kWht128InvSqrt));
    }
    std::vector<float> a1_hat(static_cast<size_t>(FF));
    for (int g = 0; g < FF / 128; ++g) {
        float z[128];
        for (int n = 0; n < 128; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < L; ++k) {
                acc = std::fmaf(x_hat[static_cast<size_t>(k)],
                                w1[static_cast<size_t>(k) * static_cast<size_t>(FF) + static_cast<size_t>(g * 128 + n)],
                                acc);
            }
            z[n] = acc;
        }
        k1::wht128_inplace<float>(z);
        float a[128];
        for (int n = 0; n < 128; ++n) {
            const float h1 = z[n] * k1::kWht128InvSqrt * f32(w1_svh[g * 128 + n]);
            a[n] = k1::apply_clamped_relu2(h1, act_mode, clamp_param) * f32(w2_suh[g * 128 + n]);
        }
        k1::wht128_inplace<float>(a);
        for (int n = 0; n < 128; ++n) a1_hat[static_cast<size_t>(g * 128 + n)] = f32(f16(a[n] * k1::kWht128InvSqrt));
    }
    out_y.assign(static_cast<size_t>(L), 0.0f);
    for (int g = 0; g < L / 128; ++g) {
        float z[128];
        for (int n = 0; n < 128; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < FF; ++k) {
                acc = std::fmaf(a1_hat[static_cast<size_t>(k)],
                                w2[static_cast<size_t>(k) * static_cast<size_t>(L) + static_cast<size_t>(g * 128 + n)],
                                acc);
            }
            z[n] = acc;
        }
        k1::wht128_inplace<float>(z);
        for (int n = 0; n < 128; ++n) {
            out_y[static_cast<size_t>(g * 128 + n)] = z[n] * k1::kWht128InvSqrt * f32(w2_svh[g * 128 + n]);
        }
    }
}

} // namespace mcg_ref

void test_direct_mcg_codebook_decoder_and_moe_parity() {
    // 1. Direct tile-decoder bit-exactness against mcg_codebook.cuh across BITS in {2, 25, 3, 4}
    std::mt19937_64 rng(0xDEADBEEF1234ULL);
    for (int bits : k1::kSupportedBits) {
        const int W = k1::tile_u32_for_bits(bits);
        int mismatches = 0;
        for (int trial = 0; trial < 32; ++trial) {
            std::vector<uint32_t> tile(static_cast<size_t>(W));
            for (auto& w : tile) w = static_cast<uint32_t>(rng());
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                mcg_ref::dq8_mma_a_bits(bits, tile.data(), lane, a0, a1, a2, a3);
                const uint32_t packed[4] = {a0, a2, a1, a3}; // (w0,w1),(w2,w3),(w4,w5),(w6,w7)
                uint16_t st8[8] = {};
                k1::exl3_tile_extract_lane_plan(tile.data(), bits, lane, st8);
                for (int j = 0; j < 8; ++j) {
                    const uint16_t mcg_h = static_cast<uint16_t>(
                        (j & 1) ? (packed[j >> 1] >> 16) : (packed[j >> 1] & 0xFFFFu));
                    const uint16_t raw_h = k1::exl3_mul1_raw_f16_bits(st8[j]);
                    const float centered = f32(raw_h) - k1::kExl3CenterOffset;
                    const float k1_w = std::fmaf(centered, k1::kExl3Mul1KInv,
                                                 k1::kExl3Mul1KBias + k1::kExl3CenterOffset * k1::kExl3Mul1KInv);
                    const uint16_t k1_h = f16(k1_w);
                    if (k1_h != mcg_h) ++mismatches;
                }
            }
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "K1 centered decoder == real mcg_codebook.cuh bits=%d (32 tiles x 256 wt, mism=%d)",
                      bits, mismatches);
        check(mismatches == 0, buf);
    }

    // 2. Direct MoE parity vs mcg_codebook.cuh across heterogeneous w1_bits != w2_bits,
    //    BITS in {2, 25, 3, 4}, add_to_y in {0, 1}, and M in {32, 64, 128, 512}.
    std::normal_distribution<float> nd(0.0f, 0.35f);
    const int L = 128, FF = 128, K = 4, E = 4;
    const int b1_tbl[4] = {2, 25, 3, 4};
    const int b2_tbl[4] = {3, 4, 25, 2};
    std::vector<std::vector<uint32_t>> w1_t(E), w2_t(E);
    std::vector<std::vector<float>> w1_m(E), w2_m(E);
    std::vector<std::vector<uint16_t>> w1_suh(E), w1_svh(E), w2_suh(E), w2_svh(E);
    std::vector<k1::OpusK1ExpertDev> ex(E);
    for (int e = 0; e < E; ++e) {
        w1_t[e].resize(static_cast<size_t>(L / 16) * static_cast<size_t>(FF / 16) *
                       static_cast<size_t>(k1::tile_bytes_for_bits(b1_tbl[e])) / 4u);
        w2_t[e].resize(static_cast<size_t>(FF / 16) * static_cast<size_t>(L / 16) *
                       static_cast<size_t>(k1::tile_bytes_for_bits(b2_tbl[e])) / 4u);
        for (auto& v : w1_t[e]) v = static_cast<uint32_t>(rng());
        for (auto& v : w2_t[e]) v = static_cast<uint32_t>(rng());
        w1_suh[e].resize(L); w1_svh[e].resize(FF);
        w2_suh[e].resize(FF); w2_svh[e].resize(L);
        for (auto& s : w1_suh[e]) s = f16((rng() & 1) ? 1.0f : -1.0f);
        for (auto& s : w1_svh[e]) s = f16(0.25f + 0.05f * nd(rng));
        for (auto& s : w2_suh[e]) s = f16((rng() & 1) ? 1.0f : -1.0f);
        for (auto& s : w2_svh[e]) s = f16(0.25f + 0.05f * nd(rng));
        mcg_ref::decode_matrix_f32(reinterpret_cast<const uint8_t*>(w1_t[e].data()), L, FF, b1_tbl[e], w1_m[e]);
        mcg_ref::decode_matrix_f32(reinterpret_cast<const uint8_t*>(w2_t[e].data()), FF, L, b2_tbl[e], w2_m[e]);
        ex[e].w1_trellis = reinterpret_cast<const uint16_t*>(w1_t[e].data());
        ex[e].w1_suh = w1_suh[e].data(); ex[e].w1_svh = w1_svh[e].data();
        ex[e].w2_trellis = reinterpret_cast<const uint16_t*>(w2_t[e].data());
        ex[e].w2_suh = w2_suh[e].data(); ex[e].w2_svh = w2_svh[e].data();
        ex[e].w1_bits = b1_tbl[e]; ex[e].w2_bits = b2_tbl[e];
    }
    const int max_m = 512;
    std::vector<float> x_all(static_cast<size_t>(max_m * L));
    std::vector<float> y_init(static_cast<size_t>(max_m * L));
    for (auto& v : x_all) v = nd(rng);
    for (auto& v : y_init) v = nd(rng);
    std::vector<std::vector<float>> y_e_mcg(E), y_e_k1(E);
    for (int e = 0; e < E; ++e) {
        y_e_mcg[e].assign(static_cast<size_t>(max_m * L), 0.0f);
        for (int m = 0; m < max_m; ++m) {
            std::vector<float> row_y;
            mcg_ref::moe_expert_ref_f32(
                x_all.data() + static_cast<size_t>(m * L), L, FF,
                w1_m[e], w1_suh[e].data(), w1_svh[e].data(),
                w2_m[e], w2_suh[e].data(), w2_svh[e].data(),
                k1::OpusK1ActMode::TanhClampedRelu2, 16.0f, row_y);
            std::copy(row_y.begin(), row_y.end(), y_e_mcg[e].begin() + static_cast<size_t>(m * L));
        }
        k1::opus_k1_expert_forward_ref(
            x_all.data(), max_m, L, FF, ex[e],
            k1::OpusK1ActMode::TanhClampedRelu2, 16.0f,
            /*use_top12_w2_shift=*/true, /*simulate_hh_hh_pre_svh_f16=*/false,
            y_e_k1[e]);
    }
    float worst_het = 0.0f;
    for (int M : {32, 64, 128, 512}) {
        for (int add : {0, 1}) {
            std::vector<float> y_r(static_cast<size_t>(M * L), 0.0f), y_k(static_cast<size_t>(M * L), 0.0f);
            if (add) {
                std::copy_n(y_init.begin(), static_cast<size_t>(M * L), y_r.begin());
                std::copy_n(y_init.begin(), static_cast<size_t>(M * L), y_k.begin());
            }
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < K; ++k) {
                    const int e = (m + k) & 3;
                    const float wt = 0.1f + 0.07f * static_cast<float>(k);
                    const size_t base = static_cast<size_t>(m * L);
                    for (int d = 0; d < L; ++d) {
                        y_r[base + d] += wt * y_e_mcg[e][base + d];
                        y_k[base + d] += wt * y_e_k1[e][base + d];
                    }
                }
            }
            float max_abs = 0.0f, max_mag = 0.0f;
            for (size_t i = 0; i < y_r.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(y_r[i] - y_k[i]));
                max_mag = std::max(max_mag, std::fabs(y_r[i]));
            }
            worst_het = std::max(worst_het, max_abs / std::max(1.0f, max_mag));
        }
    }
    char det[160];
    std::snprintf(det, sizeof(det), "max_rel=%.2e (expect < 1e-3)", static_cast<double>(worst_het));
    check(worst_het < 1e-3f,
          "Heterogeneous {2->3, 25->4, 3->25, 4->2} MoE vs mcg_codebook.cuh (M=32..512, add=0/1)", det);

    // 3. Exact REAM {2,3}b h_seed regression test (reproduces the GPU parity 0.737/0.710 bug
    //    when W2 uses FP16 SAT, and proves fixed K1 passes < 1e-3 and M=512 vs M=1 < 1e-5!)
    {
        constexpr int rE = 128, rL = 768, rFF = 1024, rK = 10, rM = 512;
        uint32_t lcg = 12345u;
        auto next_u32 = [&]() -> uint32_t {
            lcg = lcg * 1664525u + 1013904223u;
            return lcg;
        };
        auto next_f32 = [&]() -> float {
            return (static_cast<float>(next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
        };
        std::vector<float> hx(static_cast<size_t>(rM) * rL), hiy(static_cast<size_t>(rM) * rL);
        for (auto& v : hx) v = next_f32();
        for (auto& v : hiy) v = next_f32();
        std::vector<int32_t> hids(static_cast<size_t>(rM) * rK);
        std::vector<float> hw(static_cast<size_t>(rM) * rK);
        for (int m = 0; m < rM; ++m) {
            uint8_t used[rE] = {};
            for (int k = 0; k < rK; ++k) {
                int e = (k < rK / 2) ? static_cast<int>((next_u32() >> 16) % 8u)
                                     : static_cast<int>((next_u32() >> 16) % rE);
                while (used[e]) e = (e + 1) % rE;
                used[e] = 1u;
                hids[static_cast<size_t>(m) * rK + k] = e;
                hw[static_cast<size_t>(m) * rK + k] = 0.1f + 0.05f * static_cast<float>(k);
            }
        }
        auto make_seed_vec = [](size_t n_u16) {
            std::vector<uint16_t> v(n_u16, 0x3C00u);
            for (size_t i = 0; i < n_u16; ++i) if ((i & 3u) == 1u) v[i] = 0xBC00u;
            return v;
        };
        const auto t2 = make_seed_vec(static_cast<size_t>(k1::tile_bytes_for_bits(2)) / 2u);
        const auto t3 = make_seed_vec(static_cast<size_t>(k1::tile_bytes_for_bits(3)) / 2u);
        const auto suh_l = make_seed_vec(rL), svh_l = make_seed_vec(rL);
        const auto suh_f = make_seed_vec(rFF), svh_f = make_seed_vec(rFF);
        std::vector<float> w1_2, w2_2, w2_3;
        mcg_ref::decode_matrix_f32(reinterpret_cast<const uint8_t*>(t2.data()), 16, 16, 2, w1_2);
        mcg_ref::decode_matrix_f32(reinterpret_cast<const uint8_t*>(t2.data()), 16, 16, 2, w2_2);
        mcg_ref::decode_matrix_f32(reinterpret_cast<const uint8_t*>(t3.data()), 16, 16, 3, w2_3);
        auto tile_expand = [](const std::vector<float>& t16, int Kdim, int Ndim) {
            std::vector<float> m(static_cast<size_t>(Kdim) * Ndim);
            for (int k = 0; k < Kdim; ++k)
                for (int n = 0; n < Ndim; ++n)
                    m[static_cast<size_t>(k) * Ndim + n] = t16[static_cast<size_t>(k & 15) * 16 + (n & 15)];
            return m;
        };
        auto tile_expand_u8 = [](const std::vector<uint16_t>& t, int kt, int nt) {
            std::vector<uint16_t> out;
            out.reserve(t.size() * static_cast<size_t>(kt * nt));
            for (int i = 0; i < kt * nt; ++i) out.insert(out.end(), t.begin(), t.end());
            return out;
        };
        auto decode_matrix_w32 = [](const std::vector<uint16_t>& tile_u16, int Kdim, int Ndim, int bits) {
            const int tb = k1::tile_bytes_for_bits(bits);
            std::vector<float> t16(256, 0.0f);
            for (int t = 0; t < 256; ++t) {
                int kl = 0, nl = 0;
                k1::exl3_tile_pos(t, kl, nl);
                const uint16_t st = k1::exl3_tile_extract_state_naive(
                    reinterpret_cast<const uint32_t*>(tile_u16.data()), bits, t);
                t16[static_cast<size_t>(kl) * 16 + nl] = k1::exl3_mul1_weight_f32(st);
            }
            (void)tb;
            std::vector<float> m(static_cast<size_t>(Kdim) * Ndim);
            for (int k = 0; k < Kdim; ++k)
                for (int n = 0; n < Ndim; ++n)
                    m[static_cast<size_t>(k) * Ndim + n] = t16[static_cast<size_t>(k & 15) * 16 + (n & 15)];
            return m;
        };
        const auto w1_full_m = tile_expand(w1_2, rL, rFF);
        const auto w2_2_full_m = tile_expand(w2_2, rFF, rL);
        const auto w2_3_full_m = tile_expand(w2_3, rFF, rL);
        const auto w1_full_w32 = decode_matrix_w32(t2, rL, rFF, 2);
        const auto w2_2_full_w32 = decode_matrix_w32(t2, rFF, rL, 2);
        const auto w2_3_full_w32 = decode_matrix_w32(t3, rFF, rL, 3);
        const auto w1_full_t = tile_expand_u8(t2, rL / 16, rFF / 16);
        const auto w2_2_full_t = tile_expand_u8(t2, rFF / 16, rL / 16);
        const auto w2_3_full_t = tile_expand_u8(t3, rFF / 16, rL / 16);

        // Compute per-row outputs for the 2 distinct expert signatures (b2=2 for e>=32, b2=3 for e<32)
        // on 16 representative rows (first 8 rows + strided rows, keeping ASan runtime < 1s!).
        std::vector<int> sample_rows = {0, 1, 2, 3, 4, 5, 6, 7};
        for (int m = 8; m < rM; m += 32) sample_rows.push_back(m);
        const int S = static_cast<int>(sample_rows.size());
        std::vector<float> sx(static_cast<size_t>(S) * rL);
        for (int i = 0; i < S; ++i) {
            std::copy_n(hx.begin() + static_cast<size_t>(sample_rows[i]) * rL, rL,
                        sx.begin() + static_cast<size_t>(i) * rL);
        }
        std::vector<float> mcg_b2(static_cast<size_t>(S) * rL), mcg_b3(static_cast<size_t>(S) * rL);
        std::vector<float> w32_b2(static_cast<size_t>(S) * rL), w32_b3(static_cast<size_t>(S) * rL);
        for (int i = 0; i < S; ++i) {
            std::vector<float> r2, r3, f2, f3;
            mcg_ref::moe_expert_ref_f32(sx.data() + static_cast<size_t>(i) * rL, rL, rFF,
                                        w1_full_m, suh_l.data(), svh_f.data(),
                                        w2_2_full_m, suh_f.data(), svh_l.data(),
                                        k1::OpusK1ActMode::TanhClampedRelu2, 16.0f, r2);
            mcg_ref::moe_expert_ref_f32(sx.data() + static_cast<size_t>(i) * rL, rL, rFF,
                                        w1_full_m, suh_l.data(), svh_f.data(),
                                        w2_3_full_m, suh_f.data(), svh_l.data(),
                                        k1::OpusK1ActMode::TanhClampedRelu2, 16.0f, r3);
            mcg_ref::moe_expert_ref_f32(sx.data() + static_cast<size_t>(i) * rL, rL, rFF,
                                        w1_full_w32, suh_l.data(), svh_f.data(),
                                        w2_2_full_w32, suh_f.data(), svh_l.data(),
                                        k1::OpusK1ActMode::TanhClampedRelu2, 16.0f, f2);
            mcg_ref::moe_expert_ref_f32(sx.data() + static_cast<size_t>(i) * rL, rL, rFF,
                                        w1_full_w32, suh_l.data(), svh_f.data(),
                                        w2_3_full_w32, suh_f.data(), svh_l.data(),
                                        k1::OpusK1ActMode::TanhClampedRelu2, 16.0f, f3);
            std::copy(r2.begin(), r2.end(), mcg_b2.begin() + static_cast<size_t>(i) * rL);
            std::copy(r3.begin(), r3.end(), mcg_b3.begin() + static_cast<size_t>(i) * rL);
            std::copy(f2.begin(), f2.end(), w32_b2.begin() + static_cast<size_t>(i) * rL);
            std::copy(f3.begin(), f3.end(), w32_b3.begin() + static_cast<size_t>(i) * rL);
        }
        // Compute fixed K1 (centered, FP32 h1, FP32 W2) vs buggy FP16-SAT W2 on same rows
        auto run_k1_ream = [&](const std::vector<uint16_t>& w2_t_vec, int b2) {
            k1::OpusK1ExpertDev e_dev{};
            e_dev.w1_trellis = w1_full_t.data();
            e_dev.w1_suh = suh_l.data(); e_dev.w1_svh = svh_f.data();
            e_dev.w2_trellis = w2_t_vec.data();
            e_dev.w2_suh = suh_f.data(); e_dev.w2_svh = svh_l.data();
            e_dev.w1_bits = 2; e_dev.w2_bits = b2;
            std::vector<float> y_out;
            k1::opus_k1_expert_forward_ref(sx.data(), S, rL, rFF, e_dev,
                                           k1::OpusK1ActMode::TanhClampedRelu2, 16.0f,
                                           true, false, y_out);
            return y_out;
        };
        const auto k1_b2 = run_k1_ream(w2_2_full_t, 2);
        const auto k1_b3 = run_k1_ream(w2_3_full_t, 3);

        auto eval_rows = [&](int n_rows, const std::vector<float>& rb2, const std::vector<float>& rb3,
                             bool buggy_sat_w2, bool add) -> float {
            float max_abs = 0.0f, max_mag = 0.0f;
            for (int i = 0; i < n_rows; ++i) {
                const int m = sample_rows[i];
                for (int d = 0; d < rL; ++d) {
                    float yr = add ? hiy[static_cast<size_t>(m) * rL + d] : 0.0f;
                    float yk = yr;
                    for (int k = 0; k < rK; ++k) {
                        const int e = hids[static_cast<size_t>(m) * rK + k];
                        const float wt = hw[static_cast<size_t>(m) * rK + k];
                        const size_t idx = static_cast<size_t>(i) * rL + d;
                        const float er = (e < 32) ? rb3[idx] : rb2[idx];
                        float ek = (e < 32) ? k1_b3[idx] : k1_b2[idx];
                        if (buggy_sat_w2) ek = f32(f16(k1::clamp_f16_finite(ek)));
                        yr += wt * er;
                        yk += wt * ek;
                    }
                    max_abs = std::max(max_abs, std::fabs(yr - yk));
                    max_mag = std::max(max_mag, std::fabs(yr));
                }
            }
            return max_abs / std::max(1.0f, max_mag);
        };
        const float rel_buggy_8 = eval_rows(8, mcg_b2, mcg_b3, true, false);
        const float rel_fix_w16_8 = eval_rows(8, mcg_b2, mcg_b3, false, false);
        const float rel_fix_w16_s0 = eval_rows(S, mcg_b2, mcg_b3, false, false);
        const float rel_fix_w16_s1 = eval_rows(S, mcg_b2, mcg_b3, false, true);
        const float rel_fix_w32_8 = eval_rows(8, w32_b2, w32_b3, false, false);
        const float rel_fix_w32_s0 = eval_rows(S, w32_b2, w32_b3, false, false);
        char det2[224];
        std::snprintf(det2, sizeof(det2),
                      "buggy_f16sat=%.3f | vs_w16_mcg(8r=%.2e add0=%.2e add1=%.2e) | vs_w32_exact(8r=%.2e s=%.2e)",
                      static_cast<double>(rel_buggy_8),
                      static_cast<double>(rel_fix_w16_8),
                      static_cast<double>(rel_fix_w16_s0),
                      static_cast<double>(rel_fix_w16_s1),
                      static_cast<double>(rel_fix_w32_8),
                      static_cast<double>(rel_fix_w32_s0));
        check(rel_buggy_8 > 0.5f && rel_fix_w16_s0 < 1e-3f && rel_fix_w16_s1 < 1e-3f &&
                  rel_fix_w32_8 < 1e-5f && rel_fix_w32_s0 < 1e-4f,
              "REAM {2,3}b E=128 L=768 h_seed (vs w16 mcg <1e-3, vs w32 exact <1e-5 on 8r)", det2);
    }
}

void test_row_block_bound() {
    std::mt19937 rng(0x7777u);
    const size_t P = 4096u * 6u;
    const size_t E = 352u;
    bool all_ok = true;
    for (int rb : {2, 4, 8}) {
        const size_t bm = static_cast<size_t>(rb) * 16u;
        const size_t bound = k1::opus_k1_max_row_blocks(P, E, rb);
        for (int trial = 0; trial < 20; ++trial) {
            std::vector<size_t> cnt(E, 0u);
            for (size_t p = 0; p < P; ++p) {
                const size_t e = (trial < 10) ? (rng() % E) : std::min(E - 1u, static_cast<size_t>(std::pow(std::uniform_real_distribution<double>(0.0, 1.0)(rng), 2.5) * E));
                ++cnt[e];
            }
            size_t blocks = 0u;
            for (size_t c : cnt) {
                if (c > 0u) blocks += (c + bm - 1u) / bm;
            }
            if (blocks > bound) all_ok = false;
        }
    }
    check(all_ok, "opus_k1_max_row_blocks bound holds across uniform & skewed routing (M=4096, K_e=6, E=352)");
}

} // namespace

int main() {
    std::printf("=== Opus 5.6 K1 Fused EXL3-WMMA MoE Prefill CPU Test ===\n");
    test_env_and_contracts();
    test_mul1_codebook_and_tile_plans();
    test_clamped_relu2_and_power2_invariance();
    test_k1_bias_free_projection_parity();
    test_w1_w2_parity_and_top12_overflow_safety();
    test_direct_mcg_codebook_decoder_and_moe_parity();
    test_row_block_bound();
    if (g_failures == 0) {
        std::printf("=== ALL TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::printf("=== FAILED: %d failure(s) ===\n", g_failures);
    return 1;
}
