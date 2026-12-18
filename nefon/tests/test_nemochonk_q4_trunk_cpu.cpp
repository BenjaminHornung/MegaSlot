#include "nemochonk_q4_trunk.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace hf::nemochonk;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    } else {
        std::printf("[PASS] %s\n", msg);
        ++g_pass;
    }
}

std::vector<float> dequantize_q4_to_f32_ref(
    const uint8_t* q4,
    const uint16_t* scales_f16,
    int rows,
    int cols)
{
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    const int ng = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* q_row  = q4 + static_cast<size_t>(r) * static_cast<size_t>(cols / 2);
        const uint16_t* s_row = scales_f16 + static_cast<size_t>(r) * static_cast<size_t>(ng);
        float* d_row          = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int g = 0; g < ng; ++g) {
            const float sc = q4_fp16_bits_to_f32(s_row[g]);
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = q_row[g * 16 + i];
                d_row[g * 32 + 2 * i + 0] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
                d_row[g * 32 + 2 * i + 1] = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8) * sc;
            }
        }
    }
    return out;
}

void test_fp16_roundtrip() {
    check(q4_f32_to_fp16_bits(0.0f) == 0x0000u, "FP16(+0.0f) == 0x0000");
    check(q4_f32_to_fp16_bits(-0.0f) == 0x8000u, "FP16(-0.0f) == 0x8000");
    check(q4_f32_to_fp16_bits(1.0f) == 0x3C00u, "FP16(1.0f) == 0x3C00");
    check(q4_f32_to_fp16_bits(-2.0f) == 0xC000u, "FP16(-2.0f) == 0xC000");
    check(q4_f32_to_fp16_bits(65504.0f) == 0x7BFFu, "FP16(65504.0f) == 0x7BFF");
    check(q4_f32_to_fp16_bits(1.0f / 16384.0f) == 0x0400u, "FP16(2^-14 smallest normal) == 0x0400");
    check(q4_f32_to_fp16_bits(1.0f / 16777216.0f) == 0x0001u, "FP16(2^-24 smallest subnormal) == 0x0001");

    check(q4_fp16_bits_to_f32(0x0000u) == 0.0f, "FP16->F32(0x0000) == 0.0f");
    check(q4_fp16_bits_to_f32(0x3C00u) == 1.0f, "FP16->F32(0x3C00) == 1.0f");
    check(q4_fp16_bits_to_f32(0x7BFFu) == 65504.0f, "FP16->F32(0x7BFF) == 65504.0f");
    check(q4_fp16_bits_to_f32(0x0400u) == (1.0f / 16384.0f), "FP16->F32(0x0400) == 2^-14");
    check(q4_fp16_bits_to_f32(0x0001u) == (1.0f / 16777216.0f), "FP16->F32(0x0001) == 2^-24");
}

void test_gaussian_snr_and_nibble_range() {
    const int rows = 128;
    const int cols = 3072; // NemoChonk dim
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.02f);

    std::vector<float> w_f32(n);
    for (size_t i = 0; i < n; ++i) {
        w_f32[i] = dist(rng);
    }

    std::vector<uint8_t> q4(q4_trunk_q4_bytes(rows, cols));
    std::vector<uint16_t> scales(q4_trunk_scale_bytes(rows, cols) / sizeof(uint16_t));

    quantize_f32_to_q4_trunk_cpu(w_f32.data(), q4.data(), scales.data(), rows, cols);

    // Check every nibble is strictly in [1, 15] (q in [-7, +7] + 8)
    bool all_nibbles_valid = true;
    for (uint8_t b : q4) {
        const uint8_t lo = b & 0x0Fu;
        const uint8_t hi = (b >> 4) & 0x0Fu;
        if (lo < 1u || lo > 15u || hi < 1u || hi > 15u) {
            all_nibbles_valid = false;
            break;
        }
    }
    check(all_nibbles_valid, "All Q4Sym32 nibbles strictly in [1, 15] (signed [-7, +7])");

    // Dequantize to FP32 and to BF16 and compute SNR
    std::vector<float> w_deq_f32 = dequantize_q4_to_f32_ref(q4.data(), scales.data(), rows, cols);
    std::vector<uint16_t> w_deq_bf16(n);
    dequantize_q4_trunk_to_bf16_cpu(q4.data(), scales.data(), w_deq_bf16.data(), rows, cols);

    double sig_pow = 0.0;
    double err_f32_pow = 0.0;
    double err_bf16_pow = 0.0;
    bool bf16_exact_match = true;
    for (size_t i = 0; i < n; ++i) {
        const double w = static_cast<double>(w_f32[i]);
        const double d_f32 = static_cast<double>(w_deq_f32[i]);
        const double d_bf16 = static_cast<double>(q4_bf16_bits_to_f32(w_deq_bf16[i]));
        sig_pow += w * w;
        err_f32_pow += (w - d_f32) * (w - d_f32);
        err_bf16_pow += (w - d_bf16) * (w - d_bf16);
        if (w_deq_bf16[i] != q4_f32_to_bf16_bits(w_deq_f32[i])) {
            bf16_exact_match = false;
        }
    }
    const double snr_f32_db  = 10.0 * std::log10(sig_pow / err_f32_pow);
    const double snr_bf16_db = 10.0 * std::log10(sig_pow / err_bf16_pow);
    std::printf("  [INFO] Gaussian [128x3072] Q4Sym32 SNR: FP32=%.2f dB, BF16=%.2f dB (15-level [-7,+7] g32 ceiling=20.84 dB)\n",
                snr_f32_db, snr_bf16_db);
    check(snr_f32_db > 20.5, "Gaussian round-trip quantization SNR (FP32) > 20.5 dB (within 0.35 dB of 20.84 dB ceiling)");
    check(snr_bf16_db > 20.5, "Gaussian round-trip quantization SNR (BF16) > 20.5 dB (within 0.35 dB of 20.84 dB ceiling)");
    check(bf16_exact_match, "dequantize_q4_trunk_to_bf16_cpu bit-exact vs FP32->BF16 reference");

    // Also verify bounded Uniform[-1, 1] weights achieve > 23.0 dB SNR
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    std::vector<float> w_unif(n);
    for (size_t i = 0; i < n; ++i) w_unif[i] = udist(rng);
    quantize_f32_to_q4_trunk_cpu(w_unif.data(), q4.data(), scales.data(), rows, cols);
    std::vector<float> w_unif_deq = dequantize_q4_to_f32_ref(q4.data(), scales.data(), rows, cols);
    double u_sig = 0.0, u_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double w = static_cast<double>(w_unif[i]);
        const double d = static_cast<double>(w_unif_deq[i]);
        u_sig += w * w;
        u_err += (w - d) * (w - d);
    }
    const double snr_unif_db = 10.0 * std::log10(u_sig / u_err);
    std::printf("  [INFO] Uniform[-1,1] [128x3072] Q4Sym32 SNR: FP32=%.2f dB\n", snr_unif_db);
    check(snr_unif_db > 23.0, "Uniform[-1,1] round-trip quantization SNR > 23.0 dB");
}

void test_exact_zero_preservation_and_edge_cases() {
    const int rows = 4;
    const int cols = 64; // 2 groups per row
    std::vector<float> w(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);

    // Row 0: all zeros (group 0 and group 1)
    // Row 1: sparse zeros mixed with non-zero values (including -0.0f)
    for (int c = 0; c < cols; ++c) {
        if (c % 3 == 0) {
            w[1 * cols + c] = (c % 2 == 0) ? 0.0f : -0.0f;
        } else {
            w[1 * cols + c] = (c % 2 == 0 ? 1.0f : -1.0f) * (0.1f + 0.02f * static_cast<float>(c % 7));
        }
    }
    // Row 2: tiny subnormal-scale values (~1e-6)
    for (int c = 0; c < cols; ++c) {
        w[2 * cols + c] = (c == 0) ? 0.0f : ((c % 2 == 0 ? 1.0f : -1.0f) * 1.4e-6f);
    }
    // Row 3: huge values saturating scale safely to 65504 (no Inf/NaN)
    for (int c = 0; c < cols; ++c) {
        w[3 * cols + c] = (c == 1) ? 0.0f : ((c % 2 == 0 ? 1.0f : -1.0f) * 1.0e6f);
    }

    std::vector<uint8_t> q4(q4_trunk_q4_bytes(rows, cols));
    std::vector<uint16_t> scales(q4_trunk_scale_bytes(rows, cols) / sizeof(uint16_t));
    quantize_f32_to_q4_trunk_cpu(w.data(), q4.data(), scales.data(), rows, cols);

    std::vector<uint16_t> deq_bf16(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    dequantize_q4_trunk_to_bf16_cpu(q4.data(), scales.data(), deq_bf16.data(), rows, cols);

    // Row 0 checks
    bool row0_ok = (scales[0] == 0x0000u && scales[1] == 0x0000u);
    for (int i = 0; i < cols / 2; ++i) {
        if (q4[i] != 0x88u) row0_ok = false;
    }
    for (int c = 0; c < cols; ++c) {
        if (q4_bf16_bits_to_f32(deq_bf16[c]) != 0.0f) row0_ok = false;
    }
    check(row0_ok, "All-zero group encodes as scale=0x0000, packed=0x88, dequant=0.0f");

    // Row 1 sparse zero preservation
    bool row1_zeros_exact = true;
    for (int c = 0; c < cols; ++c) {
        if (c % 3 == 0) {
            const uint8_t b = q4[1 * (cols / 2) + (c / 2)];
            const uint8_t nib = (c % 2 == 0) ? (b & 0x0Fu) : ((b >> 4) & 0x0Fu);
            const float d = q4_bf16_bits_to_f32(deq_bf16[1 * cols + c]);
            if (nib != 8u || d != 0.0f) {
                row1_zeros_exact = false;
            }
        }
    }
    check(row1_zeros_exact, "Sparse +0.0f/-0.0f inside non-zero groups encode to nibble=8 and dequant=0.0f");

    // Row 2 subnormal scale finiteness & zero preservation
    const bool row2_ok = (scales[4] != 0x0000u) &&
                         std::isfinite(q4_fp16_bits_to_f32(scales[4])) &&
                         (q4_bf16_bits_to_f32(deq_bf16[2 * cols + 0]) == 0.0f) &&
                         (q4_bf16_bits_to_f32(deq_bf16[2 * cols + 2]) > 0.0f);
    check(row2_ok, "Subnormal FP16 scale (~2e-7) preserves non-zero sign and exact zero");

    // Row 3 overflow clamp (scale clamped to 65504, zero stays 0, no NaN/Inf)
    bool row3_finite = (scales[6] == 0x7BFFu && scales[7] == 0x7BFFu);
    for (int c = 0; c < cols; ++c) {
        const float d = q4_bf16_bits_to_f32(deq_bf16[3 * cols + c]);
        if (!std::isfinite(d)) row3_finite = false;
    }
    if (q4_bf16_bits_to_f32(deq_bf16[3 * cols + 1]) != 0.0f) row3_finite = false;
    check(row3_finite, "Large weights clamp scale to FP16 max (0x7BFF) with finite dequant and exact zero");
}

void test_bf16_vs_f32_quantizer_parity() {
    const int rows = 64;
    const int cols = 768; // NemoChonk expert_latent_dim
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);

    std::mt19937 rng(1337);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<uint16_t> w_bf16(n);
    std::vector<float> w_f32(n);
    for (size_t i = 0; i < n; ++i) {
        const float v = (i % 19 == 0) ? 0.0f : dist(rng);
        w_bf16[i] = q4_f32_to_bf16_bits(v);
        w_f32[i]  = q4_bf16_bits_to_f32(w_bf16[i]);
    }

    std::vector<uint8_t> q4_from_bf16(q4_trunk_q4_bytes(rows, cols));
    std::vector<uint16_t> sc_from_bf16(q4_trunk_scale_bytes(rows, cols) / sizeof(uint16_t));
    std::vector<uint8_t> q4_from_f32(q4_trunk_q4_bytes(rows, cols));
    std::vector<uint16_t> sc_from_f32(q4_trunk_scale_bytes(rows, cols) / sizeof(uint16_t));

    quantize_bf16_to_q4_trunk_cpu(w_bf16.data(), q4_from_bf16.data(), sc_from_bf16.data(), rows, cols);
    quantize_f32_to_q4_trunk_cpu(w_f32.data(), q4_from_f32.data(), sc_from_f32.data(), rows, cols);

    const bool q4_match = (q4_from_bf16 == q4_from_f32);
    const bool sc_match = (sc_from_bf16 == sc_from_f32);
    check(q4_match && sc_match, "quantize_bf16_to_q4_trunk_cpu bit-for-bit identical to quantize_f32_to_q4_trunk_cpu");
}

void test_gemv_cpu_ref_parity() {
    const int rows = 96;
    const int cols = 1024;
    std::mt19937 rng(2026);
    std::normal_distribution<float> w_dist(0.0f, 0.05f);
    std::normal_distribution<float> x_dist(0.0f, 0.5f);

    std::vector<float> w_orig(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (float& v : w_orig) v = w_dist(rng);

    std::vector<uint8_t> q4(q4_trunk_q4_bytes(rows, cols));
    std::vector<uint16_t> scales(q4_trunk_scale_bytes(rows, cols) / sizeof(uint16_t));
    quantize_f32_to_q4_trunk_cpu(w_orig.data(), q4.data(), scales.data(), rows, cols);

    std::vector<float> w_deq = dequantize_q4_to_f32_ref(q4.data(), scales.data(), rows, cols);

    for (int M : {1, 4}) {
        std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(cols));
        for (float& v : x) v = x_dist(rng);

        // Naive FP32 GEMM on dequantized Q4 weights: Y_ref[m, r] = dot(W_deq[r, :], X[m, :])
        std::vector<float> y_gemm(static_cast<size_t>(M) * static_cast<size_t>(rows), 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < rows; ++r) {
                float acc = 0.0f;
                const float* w_r = w_deq.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
                const float* x_m = x.data() + static_cast<size_t>(m) * static_cast<size_t>(cols);
                for (int c = 0; c < cols; ++c) {
                    acc += w_r[c] * x_m[c];
                }
                y_gemm[static_cast<size_t>(m) * static_cast<size_t>(rows) + static_cast<size_t>(r)] = acc;
            }
        }

        // Case 1: add_to_y = false
        std::vector<float> y_out(static_cast<size_t>(M) * static_cast<size_t>(rows), -999.0f);
        q4_trunk_gemv_cpu_ref(q4.data(), scales.data(), x.data(), y_out.data(), rows, cols, M, false);
        float max_diff_overwrite = 0.0f;
        for (size_t i = 0; i < y_out.size(); ++i) {
            max_diff_overwrite = std::fmax(max_diff_overwrite, std::fabs(y_out[i] - y_gemm[i]));
        }

        // Case 2: add_to_y = true
        std::vector<float> y_init(static_cast<size_t>(M) * static_cast<size_t>(rows));
        for (float& v : y_init) v = x_dist(rng);
        std::vector<float> y_add = y_init;
        q4_trunk_gemv_cpu_ref(q4.data(), scales.data(), x.data(), y_add.data(), rows, cols, M, true);
        float max_diff_accum = 0.0f;
        for (size_t i = 0; i < y_add.size(); ++i) {
            const float expected = y_init[i] + y_gemm[i];
            max_diff_accum = std::fmax(max_diff_accum, std::fabs(y_add[i] - expected));
        }

        char msg1[160];
        char msg2[160];
        std::snprintf(msg1, sizeof(msg1),
            "q4_trunk_gemv_cpu_ref vs dequant FP32 GEMM (M=%d, add_to_y=false): max_abs_diff=%.2e < 1e-5",
            M, max_diff_overwrite);
        std::snprintf(msg2, sizeof(msg2),
            "q4_trunk_gemv_cpu_ref vs dequant FP32 GEMM (M=%d, add_to_y=true): max_abs_diff=%.2e < 1e-5",
            M, max_diff_accum);
        check(max_diff_overwrite < 1e-5f, msg1);
        check(max_diff_accum < 1e-5f, msg2);
    }
}

void test_nemochonk_95b_dense_trunk_footprint() {
    // NemoChonk 95B exact GPU dense trunk matrices (matching nemochonk_engine.cu):
    //   tok_embeddings.weight remains mmap'd in Host RAM; all GPU dense linear
    //   projections + LM-Head + MTP-0 dense projections live in VRAM.
    //   dim=3072, hidden_dim=12288, head_dim=256, n_heads=16, n_kv_heads=1
    //   32 GDP layers (24 qk_heads x 128, 24 v_heads x 64, householder=3)
    //   8  DSA layers (q=4096, k=256, v=256, o=3072, idx_q=512, idx_k=128, idx_w=4)
    //   4  Dense FFN layers (squared ReLU: w1 [12288, 3072], w2 [3072, 12288])
    //   28 MoE dense components (shared w1/w2 [4096,3072]+[3072,4096],
    //                            latent down/up [768,3072]+[3072,768], router [512,3072])
    //   1  LM head: output.weight [262144, 3072]
    //   1  MTP-0 layer (mtp_linear [3072, 6144] + DSA + MoE dense components)
    struct MatrixSpec {
        const char* name;
        int count;
        int rows;
        int cols;
    };

    const MatrixSpec trunk_matrices[] = {
        // 32 GDP layers
        {"gdp.wqkv",            32, 16896,  3072},
        {"gdp.wo_gate",         32,  1536,  3072},
        {"gdp.w_decay",         32,    24,  3072},
        {"gdp.w_beta",          32,    72,  3072},
        {"gdp.wo",              32,  3072,  1536},
        // 8 DSA layers + indexers
        {"dsa.wq",               8,  4096,  3072},
        {"dsa.wk",               8,   256,  3072},
        {"dsa.wv",               8,   256,  3072},
        {"dsa.wo",               8,  3072,  4096},
        {"dsa.idx_wq_b",         8,   512,  3072},
        {"dsa.idx_wk",           8,   128,  3072},
        {"dsa.idx_weights_proj", 8,     4,  3072},
        // 4 Dense FFN layers
        {"dense.w1",             4, 12288,  3072},
        {"dense.w2",             4,  3072, 12288},
        // 28 MoE dense trunk matrices (shared expert + latent + router)
        {"moe.shared_w1",       28,  4096,  3072},
        {"moe.shared_w2",       28,  3072,  4096},
        {"moe.latent_down",     28,   768,  3072},
        {"moe.latent_up",       28,  3072,   768},
        {"moe.router",          28,   512,  3072},
        // LM head
        {"output.weight",        1, 262144, 3072},
        // 1 MTP-0 draft layer (mtp_linear + DSA + MoE dense components)
        {"mtp.linear",           1,  3072,  6144},
        {"mtp.dsa_wq",           1,  4096,  3072},
        {"mtp.dsa_wk",           1,   256,  3072},
        {"mtp.dsa_wv",           1,   256,  3072},
        {"mtp.dsa_wo",           1,  3072,  4096},
        {"mtp.idx_wq_b",         1,   512,  3072},
        {"mtp.idx_wk",           1,   128,  3072},
        {"mtp.idx_weights_proj", 1,     4,  3072},
        {"mtp.shared_w1",        1,  4096,  3072},
        {"mtp.shared_w2",        1,  3072,  4096},
        {"mtp.latent_down",      1,   768,  3072},
        {"mtp.latent_up",        1,  3072,   768},
        {"mtp.router",           1,   512,  3072},
    };

    bool all_cols_div32 = true;
    size_t total_params = 0;
    size_t total_q4_bytes = 0;
    size_t total_bf16_bytes = 0;
    size_t total_mxfp8_bytes = 0;

    for (const auto& m : trunk_matrices) {
        if ((m.cols & 31) != 0) {
            all_cols_div32 = false;
        }
        const size_t params = static_cast<size_t>(m.count) * static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols);
        total_params      += params;
        total_q4_bytes    += static_cast<size_t>(m.count) * q4_trunk_total_bytes(m.rows, m.cols);
        total_bf16_bytes  += params * 2u;
        total_mxfp8_bytes += params + (params / 32u); // 1 B FP8 + 1/32 B UE8M0 = 1.03125 B/param
    }

    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double q4_gib    = static_cast<double>(total_q4_bytes) / kGiB;
    const double bf16_gib  = static_cast<double>(total_bf16_bytes) / kGiB;
    const double mxfp8_gib = static_cast<double>(total_mxfp8_bytes) / kGiB;
    const double bpw       = (static_cast<double>(total_q4_bytes) * 8.0) / static_cast<double>(total_params);

    const size_t lm_head_q4_bytes = q4_trunk_total_bytes(262144, 3072);
    const double lm_head_q4_gib   = static_cast<double>(lm_head_q4_bytes) / kGiB;

    std::printf("  [INFO] NemoChonk 95B Dense Trunk: %.3fB params | BF16=%.2f GiB | MXFP8=%.2f GiB | Q4Sym32=%.2f GiB (%.2f bpw)\n",
                static_cast<double>(total_params) / 1e9, bf16_gib, mxfp8_gib, q4_gib, bpw);
    std::printf("  [INFO] LM-Head [262144x3072] Q4Sym32=%.3f GiB (argmax scratch=%d blocks)\n",
                lm_head_q4_gib, q4_trunk_argmax_scratch_elems(262144));

    check(all_cols_div32, "All NemoChonk 95B dense trunk matrices satisfy cols % 32 == 0");
    check(std::fabs(bpw - 4.5) < 1e-9, "Exact Q4Sym32 storage density == 4.50 bits/weight (0.5625 B/param)");
    check(q4_gib <= 2.5, "NemoChonk 95B dense trunk Q4Sym32 footprint <= 2.5 GiB");
    check(lm_head_q4_gib < 0.45, "LM-Head [262144x3072] Q4Sym32 footprint < 0.45 GiB");
    check((mxfp8_gib - q4_gib) >= 1.8, "Q4Sym32 saves >= 1.8 GiB VRAM vs MXFP8 dense trunk");
}

void test_struct_and_error_contracts() {
    Q4TrunkWeight empty{};
    check(!empty.valid() && empty.vram_bytes() == 0u, "Default Q4TrunkWeight is invalid with 0 VRAM bytes");

    uint8_t dummy_q4 = 0;
    uint16_t dummy_s = 0;
    Q4TrunkWeight w{&dummy_q4, &dummy_s, 64, 3072};
    check(w.valid(), "Populated Q4TrunkWeight is valid()");
    check(w.vram_bytes() == q4_trunk_total_bytes(64, 3072), "Q4TrunkWeight::vram_bytes() matches exact total");
    check(q4_trunk_argmax_scratch_elems(262144) == 65536, "q4_trunk_argmax_scratch_elems(262144) == 65536");

    bool threw_bad_cols = false;
    try {
        float x[30] = {};
        uint8_t q[15] = {};
        uint16_t s[1] = {};
        quantize_f32_to_q4_trunk_cpu(x, q, s, 1, 30);
    } catch (const std::invalid_argument&) {
        threw_bad_cols = true;
    }
    check(threw_bad_cols, "quantize_f32_to_q4_trunk_cpu rejects cols not divisible by 32");
}

} // namespace

int main() {
    std::printf("=== NemoChonk Q4Sym32 Dense Trunk CPU Unit Tests ===\n");
    test_fp16_roundtrip();
    test_gaussian_snr_and_nibble_range();
    test_exact_zero_preservation_and_edge_cases();
    test_bf16_vs_f32_quantizer_parity();
    test_gemv_cpu_ref_parity();
    test_nemochonk_95b_dense_trunk_footprint();
    test_struct_and_error_contracts();

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
