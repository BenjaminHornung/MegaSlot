// Pure CPU + ASan + UBSan unit test for Core v6 512K Activation Dump (CV6DUMP1)
// Exercises every CoreV6AuditDumper method:
//   - Disabled no-op path (0 B / 0 files)
//   - IEEE-754 FP16 & BF16 round-trip accuracy + NaN/Inf sanitization
//   - Enabled env-var dump to /tmp/test_cv6_dump + atomic flush + close
//   - Binary CV6DUMP1 header, CRC-32, geometry, tagged records, FP16/FP32 round-trip
//   - Exact 0-Plateau counter (t_2048 <= 0 fraction, min/p5/median/max, NaN skip)
//   - Exact 768-head GDP-H3 beta_bar Welford mean & <1e-4 detector
//   - Exact MoE U(M) for M in {1,2,4,7,8,16,32,64} & m_e 6-bucket histogram vs brute-force
//   - Bounds checking, nullptr safety, reservoir cap, BF16/strided modes, multithreading, cleanup
//
// Optional CLI mode:
//   ./test_corev6_audit_dump_cpu --export-synthetic <dir>
//   Writes a rich multi-layer CV6DUMP1 synthetic dump using CoreV6AuditDumper so
//   scripts/eval_core_v6_dump.py can be verified E2E against real C++ writer output.
//
// ZERO GPU usage.

#include "nemochonk_audit_dump.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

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

bool near_abs(double a, double b, double tol) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::vector<uint8_t> read_binary_file(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                std::istreambuf_iterator<char>());
}

struct DirCleanupGuard {
    std::filesystem::path dir;
    bool active = true;
    ~DirCleanupGuard() {
        if (active && !dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

// Simple deterministic PRNG for synthetic data generation
struct TestRng {
    uint64_t s = 0x123456789ABCDEF0ULL;
    explicit TestRng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_u01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    float next_gauss() {
        double u1 = std::max(1e-12, next_u01());
        double u2 = next_u01();
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

// Exports a realistic synthetic Core v6 CV6DUMP1 dump for E2E verification with eval_core_v6_dump.py.
int export_synthetic_dump(const std::string& out_dir) {
    using namespace hf::nemochonk;
    std::error_code ec;
    std::filesystem::remove_all(out_dir, ec);

    CoreV6AuditConfig cfg{};
    cfg.dump_dir        = out_dir;
    cfg.max_ctx_tokens  = 4096u;
    cfg.max_kv_tokens   = 2048u;
    cfg.max_queries     = 64u;
    cfg.max_kth_samples = 4096u;
    cfg.use_bf16        = false;

    CoreV6AuditDumper dumper;
    if (!dumper.init(cfg)) {
        std::fprintf(stderr, "Failed to init synthetic dumper at %s\n", out_dir.c_str());
        return 1;
    }

    const int N_KV = 2048;
    const int N_Q  = 64;
    const int IDX_D = static_cast<int>(cfg.idx_dim);       // 128
    const int IDX_H = static_cast<int>(cfg.idx_heads);     // 4
    const int D_H   = static_cast<int>(cfg.head_dim);      // 256
    const int N_H   = static_cast<int>(cfg.n_heads);       // 16

    // 1. Generate all 8 DSA layers with realistic low-rank structured K/idx_k, sharp & diffuse heads,
    //    and varied 0-plateau behavior (layer 7 has 25% 0-plateau, others 0-5%).
    for (int l = 0; l < static_cast<int>(cfg.num_dsa_layers); ++l) {
        TestRng rng(0xA000ULL + static_cast<uint64_t>(l) * 101ULL);

        // Low-rank latent subspaces (r=16 for idx_k, r=24 for K) so QKLT clearly beats uniform WHT-K4
        const int r_idx = 16;
        const int r_k   = 24;
        std::vector<float> B_idx(r_idx * IDX_D);
        std::vector<float> B_k(r_k * D_H);
        for (float& x : B_idx) x = rng.next_gauss() * 0.25f;
        for (float& x : B_k)   x = rng.next_gauss() * 0.25f;

        std::vector<float> idx_k(static_cast<size_t>(N_KV) * IDX_D);
        std::vector<float> k_buf(static_cast<size_t>(N_KV) * D_H);
        std::vector<float> v_buf(static_cast<size_t>(N_KV) * D_H);

        for (int t = 0; t < N_KV; ++t) {
            // Chunk-varying mean shift (4 chunks of 512 tokens) to exercise chunk-local QKLT
            const int chunk = t / 512;
            float z_idx[16];
            float z_k[24];
            for (int r = 0; r < r_idx; ++r) {
                const float scale = 1.8f / std::pow(static_cast<float>(r + 1), 0.75f);
                z_idx[r] = rng.next_gauss() * scale + ((r == (chunk % r_idx)) ? 0.6f : 0.0f);
            }
            for (int r = 0; r < r_k; ++r) {
                const float scale = 2.0f / std::pow(static_cast<float>(r + 1), 0.80f);
                z_k[r] = rng.next_gauss() * scale + ((r == (chunk % r_k)) ? 0.5f : 0.0f);
            }
            for (int d = 0; d < IDX_D; ++d) {
                float acc = rng.next_gauss() * 0.05f;
                for (int r = 0; r < r_idx; ++r) acc += z_idx[r] * B_idx[r * IDX_D + d];
                idx_k[static_cast<size_t>(t) * IDX_D + d] = acc;
            }
            for (int d = 0; d < D_H; ++d) {
                float acc = rng.next_gauss() * 0.04f;
                for (int r = 0; r < r_k; ++r) acc += z_k[r] * B_k[r * D_H + d];
                // Inject 1% outlier spikes to exercise 2% outlier table
                if ((t % 100) == 17 && d == (l * 7 + 3) % D_H) acc += 12.0f;
                k_buf[static_cast<size_t>(t) * D_H + d] = acc;
                v_buf[static_cast<size_t>(t) * D_H + d] = rng.next_gauss() * 0.6f;
            }
        }
        dumper.record_dsa_keys(l, 0, N_KV, idx_k.data(), k_buf.data(), v_buf.data());

        // Queries: idx_q aligned with B_idx, signed idx_w, attn_q with sharp (heads 0..7) & diffuse (heads 8..15)
        std::vector<float> idx_q(static_cast<size_t>(N_Q) * IDX_H * IDX_D);
        std::vector<float> idx_w(static_cast<size_t>(N_Q) * IDX_H);
        std::vector<float> attn_q(static_cast<size_t>(N_Q) * N_H * D_H);
        for (int q = 0; q < N_Q; ++q) {
            for (int j = 0; j < IDX_H; ++j) {
                // Signed weights: 3 positive, 1 negative (exact Core v6 signed w_h!)
                idx_w[static_cast<size_t>(q) * IDX_H + j] = (j == 3) ? -0.45f : (0.7f + 0.15f * j);
                float c[16];
                for (int r = 0; r < r_idx; ++r) c[r] = rng.next_gauss() / std::pow(static_cast<float>(r + 1), 0.5f);
                for (int d = 0; d < IDX_D; ++d) {
                    float acc = rng.next_gauss() * 0.04f;
                    for (int r = 0; r < r_idx; ++r) acc += c[r] * B_idx[r * IDX_D + d];
                    idx_q[(static_cast<size_t>(q) * IDX_H + j) * IDX_D + d] = acc;
                }
            }
            for (int h = 0; h < N_H; ++h) {
                // Heads 0..7 are sharp retrieval heads (pointing near a target key!), heads 8..15 diffuse
                const int target_tok = (q * 29 + h * 13 + l * 7) % (N_KV - 1) + 1;
                const bool sharp_head = (h < 8);
                for (int d = 0; d < D_H; ++d) {
                    float val = 0.0f;
                    if (sharp_head) {
                        val = 3.2f * k_buf[static_cast<size_t>(target_tok) * D_H + d] + rng.next_gauss() * 0.15f;
                    } else {
                        val = rng.next_gauss() * 0.35f;
                    }
                    attn_q[(static_cast<size_t>(q) * N_H + h) * D_H + d] = val;
                }
            }
        }
        dumper.record_dsa_queries(l, N_Q, idx_q.data(), idx_w.data(), attn_q.data());

        // Zero-plateau kth_scores
        std::vector<float> kth(200);
        for (int i = 0; i < 200; ++i) {
            if (l == 7 && i < 50) {
                kth[i] = -0.05f * static_cast<float>(i % 5); // 25% 0-plateau on layer 7
            } else if (l == 3 && i < 6) {
                kth[i] = 0.0f; // 3% 0-plateau on layer 3
            } else {
                kth[i] = 0.35f + 0.02f * static_cast<float>(i % 50) + 0.1f * static_cast<float>(l);
            }
        }
        dumper.record_dsa_zero_plateau(l, static_cast<int>(kth.size()), kth.data());
    }

    // 2. Generate all 32 x 24 = 768 GDP-H3 heads (all healthy >= 0.015 except 1 flagged head at L=14, H=9!)
    const int GDP_TOKS = 32;
    std::vector<float> beta_buf(static_cast<size_t>(GDP_TOKS) * cfg.gdp_heads * cfg.gdp_householder);
    for (uint32_t l = 0; l < cfg.num_gdp_layers; ++l) {
        TestRng rng(0xB000ULL + l * 31ULL);
        for (int t = 0; t < GDP_TOKS; ++t) {
            for (uint32_t h = 0; h < cfg.gdp_heads; ++h) {
                for (uint32_t r = 0; r < cfg.gdp_householder; ++r) {
                    float b = 0.04f + 0.002f * static_cast<float>(h) + 0.005f * static_cast<float>(rng.next_u01());
                    if (l == 14u && h == 9u) {
                        b = 4.2e-5f; // intentionally below 1e-4 to test Gate 5 detector!
                    }
                    beta_buf[(static_cast<size_t>(t) * cfg.gdp_heads + h) * cfg.gdp_householder + r] = b;
                }
            }
        }
        dumper.record_gdp_beta(static_cast<int>(l), GDP_TOKS, beta_buf.data());
    }

    // 3. Generate all 28 MoE layers x 160 tokens with Zipf-like popularity + contextual correlation
    const int MOE_TOKS = 160;
    std::vector<int32_t> topk_buf(static_cast<size_t>(MOE_TOKS) * cfg.moe_topk);
    for (uint32_t m = 0; m < cfg.num_moe_layers; ++m) {
        TestRng rng(0xC000ULL + m * 53ULL);
        // Build Zipf weights over 352 experts
        std::vector<double> cdf(cfg.num_experts);
        double total = 0.0;
        for (uint32_t e = 0; e < cfg.num_experts; ++e) {
            total += 1.0 / std::pow(static_cast<double>(e + 1), 0.85);
            cdf[e] = total;
        }
        for (double& v : cdf) v /= total;

        for (int t = 0; t < MOE_TOKS; ++t) {
            std::set<int32_t> picked;
            while (picked.size() < cfg.moe_topk) {
                const double u = rng.next_u01();
                auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                int32_t eid = static_cast<int32_t>(std::distance(cdf.begin(), it));
                if (eid >= static_cast<int32_t>(cfg.num_experts)) eid = static_cast<int32_t>(cfg.num_experts) - 1;
                picked.insert(eid);
            }
            int k = 0;
            for (int32_t eid : picked) {
                topk_buf[static_cast<size_t>(t) * cfg.moe_topk + k++] = eid;
            }
        }
        dumper.record_moe_topk(static_cast<int>(m), MOE_TOKS, topk_buf.data());
    }

    if (!dumper.close()) {
        std::fprintf(stderr, "Failed to close synthetic dumper\n");
        return 1;
    }
    std::printf("[EXPORT] Synthetic CV6DUMP1 written to %s\n", out_dir.c_str());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--export-synthetic") == 0) {
        return export_synthetic_dump(argv[2]);
    }

    using namespace hf::nemochonk;
    using namespace hf::nemochonk::audit_detail;

    // ------------------------------------------------------------------------
    // 1. Disabled No-Op Path (0 B heap, 0 files written)
    // ------------------------------------------------------------------------
    {
        hf::env::unset("NEFON_COREV6_AUDIT_DUMP");
        CoreV6AuditDumper d;
        check(!d.enabled(), "default-constructed CoreV6AuditDumper is disabled");
        check(!d.init_from_env(), "init_from_env returns false when NEFON_COREV6_AUDIT_DUMP unset");
        check(!d.enabled(), "remains disabled after unset init_from_env");

        // All calls are safe fast no-ops even with null/invalid args
        d.record_dsa_keys(0, 0, 10, nullptr, nullptr, nullptr);
        d.record_dsa_queries(0, 10, nullptr, nullptr, nullptr);
        d.record_dsa_zero_plateau(0, 10, nullptr);
        d.record_gdp_beta(0, 10, nullptr);
        d.record_moe_topk(0, 10, nullptr);
        check(!d.flush_summary_json(), "flush_summary_json returns false when disabled");
        check(d.close(), "close returns true cleanly when disabled");

        // Sentinel disabled tokens
        for (const char* tok : {"", "0", "false", "OFF", "none", "disabled"}) {
            hf::env::set("NEFON_COREV6_AUDIT_DUMP", tok);
            check(!d.init_from_env() && !d.enabled(), "disabled token keeps dumper off");
        }
        hf::env::unset("NEFON_COREV6_AUDIT_DUMP");
    }

    // ------------------------------------------------------------------------
    // 2. Portable IEEE-754 FP16 & BF16 Round-Trip + NaN/Inf Sanitization
    // ------------------------------------------------------------------------
    {
        const std::vector<float> exact_vals = {
            0.0f, -0.0f, 1.0f, -1.0f, 2.0f, -0.5f, 0.25f, 1024.0f, -2048.0f, 65504.0f, -65504.0f
        };
        bool exact_ok = true;
        for (float v : exact_vals) {
            const uint16_t h = fp32_to_fp16(v);
            const float rt = fp16_to_fp32(h);
            if (rt != v) exact_ok = false;
        }
        check(exact_ok, "IEEE-754 FP16 exact round-trip on powers of 2 and boundary values");

        const std::vector<float> approx_vals = {3.1415926f, -0.123456f, 42.75f, 1e-4f, 1e-5f, -777.5f};
        bool fp16_acc_ok = true;
        bool bf16_acc_ok = true;
        for (float v : approx_vals) {
            const float rt16 = fp16_to_fp32(fp32_to_fp16(v));
            const float rel16 = std::fabs(rt16 - v) / std::max(1e-6f, std::fabs(v));
            if (rel16 > 2e-3f) fp16_acc_ok = false;

            const float rtbf = bf16_to_fp32(fp32_to_bf16(v));
            const float relbf = std::fabs(rtbf - v) / std::max(1e-6f, std::fabs(v));
            if (relbf > 5e-3f) bf16_acc_ok = false;
        }
        check(fp16_acc_ok, "FP16 round-trip relative error < 2e-3 on normals/subnormals");
        check(bf16_acc_ok, "BF16 round-trip relative error < 5e-3");

        // Overflow saturation & NaN/Inf sanitization
        uint64_t nf_cnt = 0u;
        check(fp16_to_fp32(fp32_to_fp16(1e9f, &nf_cnt)) == 65504.0f && nf_cnt == 0u,
              "FP16 saturates +1e9f to +65504.0f");
        check(fp16_to_fp32(fp32_to_fp16(-1e9f, &nf_cnt)) == -65504.0f && nf_cnt == 0u,
              "FP16 saturates -1e9f to -65504.0f");
        check(fp32_to_fp16(std::numeric_limits<float>::quiet_NaN(), &nf_cnt) == 0u && nf_cnt == 1u,
              "FP16 sanitizes NaN to 0 and counts it");
        check(fp32_to_fp16(std::numeric_limits<float>::infinity(), &nf_cnt) == 0u && nf_cnt == 2u,
              "FP16 sanitizes +Inf to 0 and counts it");
        check(fp32_to_bf16(-std::numeric_limits<float>::infinity(), &nf_cnt) == 0u && nf_cnt == 3u,
              "BF16 sanitizes -Inf to 0 and counts it");
    }

    // ------------------------------------------------------------------------
    // 3. Full Enabled Dump to /tmp/test_cv6_dump (env var + all 5 recorders)
    // ------------------------------------------------------------------------
    const std::filesystem::path dump_dir = "/tmp/test_cv6_dump";
    {
        std::error_code ec;
        std::filesystem::remove_all(dump_dir, ec);
    }
    DirCleanupGuard cleanup{dump_dir, true};

    {
        hf::env::set("NEFON_COREV6_AUDIT_DUMP", dump_dir.string().c_str());
        hf::env::set("NEFON_COREV6_AUDIT_MAX_CTX", "1000");
        hf::env::set("NEFON_COREV6_AUDIT_MAX_KV", "128");
        hf::env::set("NEFON_COREV6_AUDIT_MAX_QUERIES", "32");
        hf::env::set("NEFON_COREV6_AUDIT_DTYPE", "fp16");

        CoreV6AuditDumper d;
        check(d.init_from_env() && d.enabled(),
              "init_from_env enables dumper from NEFON_COREV6_AUDIT_DUMP=/tmp/test_cv6_dump");

        // 3a. DSA keys & queries on layer 0 (exact lossless <= 128) + NaN/Inf injection
        const int N_KV_L0 = 16;
        const int N_Q_L0  = 6;
        std::vector<float> idx_k0(N_KV_L0 * kCoreV6IdxDim);
        std::vector<float> k0(N_KV_L0 * kCoreV6HeadDim);
        std::vector<float> v0(N_KV_L0 * kCoreV6HeadDim);
        for (int t = 0; t < N_KV_L0; ++t) {
            for (uint32_t i = 0; i < kCoreV6IdxDim; ++i)
                idx_k0[t * kCoreV6IdxDim + i] = static_cast<float>(t) * 0.25f - static_cast<float>(i) * 0.01f;
            for (uint32_t i = 0; i < kCoreV6HeadDim; ++i) {
                k0[t * kCoreV6HeadDim + i] = static_cast<float>(t) * 0.5f + static_cast<float>(i) * 0.005f;
                v0[t * kCoreV6HeadDim + i] = -static_cast<float>(t) * 0.125f + static_cast<float>(i) * 0.002f;
            }
        }
        // Inject 2 non-finite values in layer 0
        idx_k0[3] = std::numeric_limits<float>::quiet_NaN();
        v0[7]     = std::numeric_limits<float>::infinity();
        // Record in 2 chunks out-of-order to verify positional sorting on flush!
        d.record_dsa_keys(0, 100, 8,
                          idx_k0.data() + 8 * kCoreV6IdxDim,
                          k0.data() + 8 * kCoreV6HeadDim,
                          v0.data() + 8 * kCoreV6HeadDim);
        d.record_dsa_keys(0, 10, 8, idx_k0.data(), k0.data(), v0.data());

        std::vector<float> idx_q0(N_Q_L0 * kCoreV6IdxHeads * kCoreV6IdxDim);
        std::vector<float> idx_w0(N_Q_L0 * kCoreV6IdxHeads);
        std::vector<float> attn_q0(N_Q_L0 * kCoreV6NumHeads * kCoreV6HeadDim);
        for (size_t i = 0; i < idx_q0.size(); ++i) idx_q0[i] = static_cast<float>((i % 37) - 18) * 0.05f;
        for (int q = 0; q < N_Q_L0; ++q) {
            idx_w0[q * 4 + 0] =  1.25f + 0.1f * q;
            idx_w0[q * 4 + 1] = -0.75f;
            idx_w0[q * 4 + 2] =  0.50f;
            idx_w0[q * 4 + 3] = -0.125f;
        }
        idx_w0[1] = -std::numeric_limits<float>::infinity(); // 3rd non-finite in layer 0!
        for (size_t i = 0; i < attn_q0.size(); ++i) attn_q0[i] = static_cast<float>((i % 53) - 26) * 0.02f;
        d.record_dsa_queries(0, N_Q_L0, idx_q0.data(), idx_w0.data(), attn_q0.data());

        // 3b. Reservoir & max_ctx_tokens cap test on layer 1: feed 1200 tokens (> max_ctx_tokens=1000, > max_kv=128)
        {
            std::vector<float> ik(300 * kCoreV6IdxDim, 0.5f);
            std::vector<float> kv(300 * kCoreV6HeadDim, -0.25f);
            for (int c = 0; c < 4; ++c) {
                d.record_dsa_keys(1, c * 300, 300, ik.data(), kv.data(), kv.data());
            }
        }

        // 3c. Exact 0-Plateau counter on layer 0:
        //     10 finite values: {-2.5, -0.1, 0.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 10.0} -> 4/10 = 0.4
        //     plus 3 non-finite values (NaN, +Inf, -Inf) which must be skipped!
        const std::vector<float> kth_l0 = {
            -2.5f, std::numeric_limits<float>::quiet_NaN(), -0.1f, 0.0f,
            std::numeric_limits<float>::infinity(), 0.0f, 0.5f, 1.0f,
            -std::numeric_limits<float>::infinity(), 2.0f, 3.0f, 4.0f, 10.0f
        };
        d.record_dsa_zero_plateau(0, static_cast<int>(kth_l0.size()), kth_l0.data());

        // 3d. Exact 768-head GDP-H3 beta_bar & <1e-4 detector:
        //     Populate ALL 32 layers x 24 heads x 3 Householder steps over 4 tokens.
        //     Head (5, 11) -> exact 5e-5 (< 1e-4)
        //     Head (29, 23) -> exact {1e-5, 2e-5, 3e-5} -> mean 2e-5 (< 1e-4)
        //     Head (0, 0) -> inject 1 NaN and 1 +Inf among 12 samples -> remaining 10 samples all 0.25 -> exact mean 0.25!
        for (uint32_t gl = 0; gl < kCoreV6NumGdpLayers; ++gl) {
            std::vector<float> b(4u * kCoreV6GdpHeads * kCoreV6GdpH);
            for (uint32_t t = 0; t < 4u; ++t) {
                for (uint32_t h = 0; h < kCoreV6GdpHeads; ++h) {
                    for (uint32_t r = 0; r < kCoreV6GdpH; ++r) {
                        float val = 0.02f + 0.001f * static_cast<float>(gl) + 0.0005f * static_cast<float>(h);
                        if (gl == 5u && h == 11u) {
                            val = 5.0e-5f;
                        } else if (gl == 29u && h == 23u) {
                            val = static_cast<float>((r + 1u) * 1.0e-5);
                        } else if (gl == 0u && h == 0u) {
                            val = 0.25f;
                        }
                        b[(t * kCoreV6GdpHeads + h) * kCoreV6GdpH + r] = val;
                    }
                }
            }
            if (gl == 0u) {
                b[0] = std::numeric_limits<float>::quiet_NaN();
                b[1] = std::numeric_limits<float>::infinity();
            }
            d.record_gdp_beta(static_cast<int>(gl), 4, b.data());
        }

        // 3e. Exact MoE U(M) for M in {1,2,4,7,8,16,32,64} & m_e 6-bucket histogram vs brute-force!
        const int MOE_T = 80;
        std::vector<std::vector<int32_t>> moe_seq(MOE_T);
        std::vector<int32_t> moe_flat(static_cast<size_t>(MOE_T) * kCoreV6MoeTopK);
        for (int t = 0; t < MOE_T; ++t) {
            std::vector<int32_t> row(kCoreV6MoeTopK);
            row[0] = 0;                   // always active (m_e = M)
            row[1] = 1;                   // always active (m_e = M)
            row[2] = 2 + (t % 3);         // periodic every 3 tokens
            row[3] = 5 + (t % 7);         // periodic every 7 tokens
            for (int k = 4; k < 10; ++k) {
                row[k] = 20 + ((t * 6 + (k - 4)) % 320); // mostly unique/cold experts
            }
            // Test duplicate & out-of-range handling on token 0!
            if (t == 0) {
                row[8] = 0;    // duplicate of row[0] -> deduplicated (U(1) = 8 valid unique)
                row[9] = 999;  // out-of-range (>= 352) -> ignored & counted
            }
            if (t == 1) {
                row[9] = -5;   // negative -> ignored & counted
            }
            for (uint32_t k = 0; k < kCoreV6MoeTopK; ++k) {
                moe_flat[static_cast<size_t>(t) * kCoreV6MoeTopK + k] = row[k];
            }
            // Build ground-truth deduplicated valid expert set for brute-force verification
            std::set<int32_t> uniq;
            for (int32_t eid : row) {
                if (eid >= 0 && eid < static_cast<int32_t>(kCoreV6NumExperts)) uniq.insert(eid);
            }
            moe_seq[t].assign(uniq.begin(), uniq.end());
        }
        // Record in 3 irregular batches (1, 15, 64) to test stream continuity across calls!
        d.record_moe_topk(0, 1, moe_flat.data());
        d.record_moe_topk(0, 15, moe_flat.data() + 1 * kCoreV6MoeTopK);
        d.record_moe_topk(0, 64, moe_flat.data() + 16 * kCoreV6MoeTopK);

        // 3f. Bounds / nullptr error guards
        const uint64_t inv_before = d.invalid_call_count();
        d.record_dsa_keys(-1, 0, 1, idx_k0.data(), k0.data(), v0.data());
        d.record_dsa_keys(8, 0, 1, idx_k0.data(), k0.data(), v0.data());
        d.record_dsa_keys(0, -1, 1, idx_k0.data(), k0.data(), v0.data());
        d.record_dsa_keys(0, 0, 0, idx_k0.data(), k0.data(), v0.data());
        d.record_dsa_keys(0, 0, 1, nullptr, k0.data(), v0.data());
        d.record_dsa_queries(99, 1, idx_q0.data(), idx_w0.data(), attn_q0.data());
        d.record_dsa_queries(0, 1, idx_q0.data(), nullptr, attn_q0.data());
        d.record_dsa_zero_plateau(-1, 1, kth_l0.data());
        d.record_dsa_zero_plateau(0, 1, nullptr);
        d.record_gdp_beta(32, 1, nullptr);
        d.record_moe_topk(28, 1, moe_flat.data());
        d.record_moe_topk(0, 1, nullptr);
        check(d.invalid_call_count() == inv_before + 12u,
              "all 12 out-of-bounds / nullptr calls safely rejected & counted");

        // 3g. Multithreaded stress on layers 2..5 + concurrent flush_summary_json
        std::vector<std::thread> workers;
        for (int tid = 0; tid < 4; ++tid) {
            workers.emplace_back([&, tid]() {
                std::vector<float> ik(8 * kCoreV6IdxDim, 0.25f * static_cast<float>(tid + 1));
                std::vector<float> kv(8 * kCoreV6HeadDim, -0.5f);
                std::vector<float> kth(5, 1.0f);
                for (int rep = 0; rep < 4; ++rep) {
                    d.record_dsa_keys(2 + tid, rep * 8, 8, ik.data(), kv.data(), kv.data());
                    d.record_dsa_zero_plateau(2 + tid, 5, kth.data());
                    d.record_moe_topk(1 + tid, 8, moe_flat.data() + 16 * kCoreV6MoeTopK);
                }
                d.flush_summary_json();
            });
        }
        for (auto& th : workers) th.join();
        check(std::filesystem::exists(dump_dir / "audit_summary.json"),
              "mid-run flush_summary_json created audit_summary.json atomically");

        check(d.close(), "close() succeeded and finalized all CV6DUMP1 files");
        check(!d.enabled(), "close() transitioned dumper to disabled");

        // Verify all 8 binary files exist
        bool all_bin_exist = true;
        for (uint32_t l = 0; l < kCoreV6NumDsaLayers; ++l) {
            if (!std::filesystem::exists(dump_dir / ("dsa_layer_" + std::to_string(l) + ".cv6"))) {
                all_bin_exist = false;
            }
        }
        check(all_bin_exist, "all 8 dsa_layer_<L>.cv6 binary files exist");

        // --------------------------------------------------------------------
        // 4. Parse & Verify Binary CV6DUMP1 File for Layer 0 and Layer 1
        // --------------------------------------------------------------------
        {
            const auto bytes = read_binary_file(dump_dir / "dsa_layer_0.cv6");
            Cv6FileHeader h{};
            check(Cv6FileHeader::deserialize(bytes.data(), bytes.size(), h),
                  "dsa_layer_0.cv6 CV6DUMP1 header & CRC-32 deserialize cleanly");
            check(h.version == 1u && h.header_size == 128u && h.layer_ord == 0u &&
                  h.block_idx == 3u && h.dtype == kCv6DtypeFp16 &&
                  (h.flags & kCv6FlagFinalized) != 0u,
                  "layer 0 header metadata & finalized flag match Core v6");
            check(h.num_dsa_layers == 8u && h.n_heads == 16u && h.n_kv_heads == 1u &&
                  h.head_dim == 256u && h.idx_heads == 4u && h.idx_dim == 128u &&
                  h.topk == 2048u && h.num_gdp_layers == 32u && h.gdp_heads == 24u &&
                  h.num_moe_layers == 28u && h.num_experts == 352u && h.moe_topk == 10u,
                  "layer 0 header embeds exact Core v6 geometry");
            check(h.total_ctx_tokens_seen == 16u && h.stored_kv_tokens == 16u &&
                  h.total_queries_seen == 6u && h.stored_queries == 6u &&
                  h.record_count == 3u,
                  "layer 0 header token/query/record counts exact");

            // Walk tagged records and verify exact byte layout + FP16 round-trip
            size_t off = kCv6DumpHeaderSize;
            bool saw_keys = false, saw_queries = false, saw_kth = false;
            for (uint32_t r = 0; r < h.record_count; ++r) {
                const uint32_t tag = get_u32_le(bytes.data() + off);
                const uint32_t cnt = get_u32_le(bytes.data() + off + 4u);
                const uint64_t plen = get_u64_le(bytes.data() + off + 8u);
                off += kCv6RecHeaderSize;
                const uint8_t* pay = bytes.data() + off;

                if (tag == kCv6TagDsaKeys) {
                    saw_keys = true;
                    check(cnt == 16u, "DSA keys record count == 16");
                    // Positions must be sorted ascending: 10..17, then 100..107!
                    bool pos_ok = true;
                    for (int i = 0; i < 8; ++i) {
                        if (get_i32_le(pay + i * 4) != 10 + i) pos_ok = false;
                        if (get_i32_le(pay + (8 + i) * 4) != 100 + i) pos_ok = false;
                    }
                    check(pos_ok, "DSA keys record sorted ascending by context pos (10..17, 100..107)");

                    // Verify FP16 round-trip of idx_k, k, v + NaN/Inf sanitized to 0.0f
                    const size_t idx_off = 16u * 4u;
                    const size_t k_off   = idx_off + 16u * 128u * 2u;
                    const size_t v_off   = k_off   + 16u * 256u * 2u;
                    bool rt_ok = true;
                    // Token 0 (pos=10) had idx_k0[3] = NaN -> must be 0.0f
                    if (fp16_to_fp32(get_u16_le(pay + idx_off + 3u * 2u)) != 0.0f) rt_ok = false;
                    // Token 0 (pos=10) had v0[7] = +Inf -> must be 0.0f
                    if (fp16_to_fp32(get_u16_le(pay + v_off + 7u * 2u)) != 0.0f) rt_ok = false;
                    // Check finite values round-trip accurately
                    const float got_ik = fp16_to_fp32(get_u16_le(pay + idx_off + (5u * 128u + 10u) * 2u));
                    const float exp_ik = 5.0f * 0.25f - 10.0f * 0.01f;
                    if (!near_abs(got_ik, exp_ik, 2e-3)) rt_ok = false;
                    const float got_k = fp16_to_fp32(get_u16_le(pay + k_off + (12u * 256u + 40u) * 2u));
                    const float exp_k = 12.0f * 0.5f + 40.0f * 0.005f;
                    if (!near_abs(got_k, exp_k, 5e-3)) rt_ok = false;
                    check(rt_ok, "DSA keys FP16 round-trip & NaN/Inf->0 sanitization exact");
                } else if (tag == kCv6TagDsaQueries) {
                    saw_queries = true;
                    const size_t iq_off = 6u * 4u;
                    const size_t iw_off = iq_off + 6u * 4u * 128u * 2u;
                    const float w0 = get_f32_le(pay + iw_off + 0u * 4u);
                    const float w1 = get_f32_le(pay + iw_off + 1u * 4u); // was -Inf -> 0.0f
                    const float w2 = get_f32_le(pay + iw_off + 2u * 4u);
                    const float w3 = get_f32_le(pay + iw_off + 3u * 4u);
                    check(cnt == 6u && w0 == 1.25f && w1 == 0.0f && w2 == 0.50f && w3 == -0.125f,
                          "DSA queries exact FP32 signed idx_w & -Inf->0 sanitization");
                } else if (tag == kCv6TagDsaKthScores) {
                    saw_kth = true;
                    check(cnt == 10u, "DSA kth_scores record has 10 finite samples (3 NaN/Inf skipped)");
                }
                off += static_cast<size_t>(plen);
            }
            check(saw_keys && saw_queries && saw_kth && off == bytes.size(),
                  "all 3 tagged records parsed to exact EOF byte");
        }

        // Verify layer 1 reservoir & max_ctx_tokens enforcement
        {
            const auto bytes = read_binary_file(dump_dir / "dsa_layer_1.cv6");
            Cv6FileHeader h{};
            check(Cv6FileHeader::deserialize(bytes.data(), bytes.size(), h),
                  "dsa_layer_1.cv6 header valid");
            check(h.total_ctx_tokens_seen == 1000u && h.stored_kv_tokens == 128u,
                  "layer 1 respects max_ctx_tokens=1000 and max_kv_tokens=128 reservoir cap");
        }

        // --------------------------------------------------------------------
        // 5. Verify Exact Summary JSON Metrics (0-Plateau, 768-Head GDP, MoE)
        // --------------------------------------------------------------------
        const std::string summary = read_text_file(dump_dir / "audit_summary.json");
        check(summary.find("\"format\": \"CV6DUMP1\"") != std::string::npos,
              "audit_summary.json contains CV6DUMP1 format tag");
        check(summary.find("\"finalized\": true") != std::string::npos,
              "audit_summary.json marked finalized");
        check(summary.find("\"zero_plateau_count\": 4") != std::string::npos &&
              summary.find("\"zero_plateau_fraction\": 0.4") != std::string::npos &&
              summary.find("\"min\": -2.5") != std::string::npos &&
              summary.find("\"median\": 0.75") != std::string::npos &&
              summary.find("\"max\": 10") != std::string::npos,
              "exact 0-Plateau stats (4/10 = 0.4, min=-2.5, median=0.75, max=10)");
        auto extract_head_mean = [&](const std::string& json_text,
                                     int gdp_ord, int head, int expected_count,
                                     double& out_mean) -> bool {
            std::ostringstream key;
            key << "{\"gdp_ord\": " << gdp_ord << ", \"head\": " << head
                << ", \"count\": " << expected_count << ", \"mean\": ";
            const size_t pos = json_text.find(key.str());
            if (pos == std::string::npos) return false;
            const char* num_start = json_text.c_str() + pos + key.str().size();
            char* end_ptr = nullptr;
            out_mean = std::strtod(num_start, &end_ptr);
            return end_ptr != num_start && std::isfinite(out_mean);
        };
        double m_5_11 = 0.0, m_29_23 = 0.0, m_0_0 = 0.0;
        const bool gdp_ok =
            summary.find("\"observed_heads\": 768") != std::string::npos &&
            summary.find("\"heads_below_threshold_count\": 2") != std::string::npos &&
            summary.find("\"gdp_nan_inf_skipped\": 2") != std::string::npos &&
            extract_head_mean(summary, 5, 11, 12, m_5_11) && near_abs(m_5_11, 5.0e-5, 1e-8) &&
            extract_head_mean(summary, 29, 23, 12, m_29_23) && near_abs(m_29_23, 2.0e-5, 1e-8) &&
            extract_head_mean(summary, 0, 0, 10, m_0_0) && near_abs(m_0_0, 0.25, 1e-9);
        check(gdp_ok,
              "exact 768-head GDP-H3 stats, 2 heads <1e-4 flagged, NaN/Inf skipped cleanly");

        // Brute-force ground-truth verification of MoE U(M) & m_e histogram for ALL 8 window sizes on moe_ord=0!
        // Extract moe layer 0 block from JSON (first element after "layers": [ inside "moe")
        const size_t moe_pos = summary.find("\"moe\":");
        const size_t moe_l0_pos = summary.find("\"moe_ord\": 0", moe_pos);
        const size_t moe_l1_pos = summary.find("\"moe_ord\": 1", moe_l0_pos);
        const std::string moe_l0_json = summary.substr(moe_l0_pos, moe_l1_pos - moe_l0_pos);

        bool all_moe_exact = true;
        for (uint32_t M : kCoreV6MoeWindowSizes) {
            uint64_t win_cnt = 0;
            uint64_t u_sum = 0;
            uint32_t u_min = 999999u, u_max = 0u;
            std::array<uint64_t, 6> ref_hist{};
            for (int end = static_cast<int>(M) - 1; end < MOE_T; ++end) {
                std::map<int32_t, uint32_t> counts;
                for (int t = end - static_cast<int>(M) + 1; t <= end; ++t) {
                    for (int32_t e : moe_seq[t]) ++counts[e];
                }
                const uint32_t u = static_cast<uint32_t>(counts.size());
                ++win_cnt;
                u_sum += u;
                if (u < u_min) u_min = u;
                if (u > u_max) u_max = u;
                for (const auto& [e, c] : counts) {
                    ++ref_hist[moe_occupancy_bucket(c)];
                }
            }
            const uint64_t hist_sum = std::accumulate(ref_hist.begin(), ref_hist.end(), uint64_t{0});
            if (hist_sum != u_sum) all_moe_exact = false;

            // Check exact match of window_count, u_min, u_max, and all 6 me_histogram buckets in JSON!
            std::ostringstream needle_hist;
            needle_hist << "\"" << M << "\": {\"window_count\": " << win_cnt;
            const size_t wp = moe_l0_json.find(needle_hist.str());
            if (wp == std::string::npos) {
                std::fprintf(stderr, "Missing MoE window M=%u (expected count %llu)\n",
                             M, static_cast<unsigned long long>(win_cnt));
                all_moe_exact = false;
                continue;
            }
            const size_t wend = moe_l0_json.find('\n', wp);
            const std::string wline = moe_l0_json.substr(wp, wend - wp);
            std::ostringstream exp_h;
            exp_h << "\"me_histogram\": [" << ref_hist[0] << ", " << ref_hist[1] << ", "
                  << ref_hist[2] << ", " << ref_hist[3] << ", " << ref_hist[4] << ", "
                  << ref_hist[5] << "]";
            std::ostringstream exp_mm;
            exp_mm << "\"u_min\": " << u_min << ", \"u_max\": " << u_max;
            if (wline.find(exp_h.str()) == std::string::npos ||
                wline.find(exp_mm.str()) == std::string::npos) {
                std::fprintf(stderr, "MoE M=%u mismatch!\n  got: %s\n  exp hist: %s\n  exp mm: %s\n",
                             M, wline.c_str(), exp_h.str().c_str(), exp_mm.str().c_str());
                all_moe_exact = false;
            }
        }
        check(all_moe_exact,
              "MoE U(M) & 6-bucket m_e histogram match brute-force EXACTLY across all M in {1,2,4,7,8,16,32,64}");
        check(moe_l0_json.find("\"invalid_expert_ids\": 2") != std::string::npos,
              "MoE counts 2 out-of-range expert IDs (999 and -5) cleanly");

        hf::env::unset("NEFON_COREV6_AUDIT_DUMP");
        hf::env::unset("NEFON_COREV6_AUDIT_MAX_CTX");
        hf::env::unset("NEFON_COREV6_AUDIT_MAX_KV");
        hf::env::unset("NEFON_COREV6_AUDIT_MAX_QUERIES");
        hf::env::unset("NEFON_COREV6_AUDIT_DTYPE");
    }

    // ------------------------------------------------------------------------
    // 6. Test BF16 + Strided KV Sampling Mode
    // ------------------------------------------------------------------------
    {
        const std::filesystem::path bf_dir = dump_dir / "bf16_strided";
        CoreV6AuditConfig cfg{};
        cfg.dump_dir            = bf_dir.string();
        cfg.max_ctx_tokens      = 64u;
        cfg.max_kv_tokens       = 16u;
        cfg.max_queries         = 8u;
        cfg.use_bf16            = true;
        cfg.strided_kv_sampling = true; // stride = 64/16 = 4

        CoreV6AuditDumper d;
        check(d.init(cfg), "BF16 + strided mode initialized");
        std::vector<float> ik(64 * kCoreV6IdxDim, 1.5f);
        std::vector<float> kv(64 * kCoreV6HeadDim, -3.25f);
        d.record_dsa_keys(0, 0, 64, ik.data(), kv.data(), kv.data());
        check(d.close(), "BF16 + strided mode closed");

        const auto bytes = read_binary_file(bf_dir / "dsa_layer_0.cv6");
        Cv6FileHeader h{};
        check(Cv6FileHeader::deserialize(bytes.data(), bytes.size(), h) &&
              h.dtype == kCv6DtypeBf16 && h.kv_stride == 4u && h.stored_kv_tokens == 16u,
              "BF16 + strided header exact (dtype=2, kv_stride=4, stored=16)");
        // Verify strided positions: 0, 4, 8, ..., 60
        const uint8_t* pay = bytes.data() + kCv6DumpHeaderSize + kCv6RecHeaderSize;
        bool stride_pos_ok = true;
        for (int i = 0; i < 16; ++i) {
            if (get_i32_le(pay + i * 4) != i * 4) stride_pos_ok = false;
        }
        const float got_ik = bf16_to_fp32(get_u16_le(pay + 16u * 4u));
        check(stride_pos_ok && got_ik == 1.5f, "strided positions (0,4,..,60) and BF16 payload exact");
    }

    // Explicit cleanup check
    {
        std::error_code ec;
        std::filesystem::remove_all(dump_dir, ec);
        cleanup.active = false;
        check(!std::filesystem::exists(dump_dir), "cleaned up /tmp/test_cv6_dump cleanly");
    }

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
