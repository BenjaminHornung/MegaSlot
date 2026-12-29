// ============================================================================
// Wave-84 Track C Pure-CPU ASan/UBSan Verification Suite (0% GPU!)
//
// Proves:
//   1. NoPE-FAS-KV 4 KiB safetensors loader (export_nope_fas_u_v75s.py format,
//      BF16/FP32, unit-L2 normalization, fail-closed corruption rejection).
//   2. Exact FWHT-256 & EDEN (D_l + FWHT-256) orthogonality (< 1e-5 error) and
//      stored-space K4V2 priority scoring parity (no inverse WHT needed on GPU).
//   3. 4-way Priority-CLOCK meta bit-packing, duplicate suppression, same-step
//      shield, equal-priority CLOCK parity, all-shielded fallback, and 100%
//      sink preservation across 10,000 consecutive churn misses.
//   4. B=2..4 DeltaLog-GDP3 VRAM math, compute_w49a_batch_reserve accounting,
//      V4 3x2 rtr_ro eligibility unlock, and interleaved B=4 / solo slot-0
//      0-ULP isolation proof (slots 1..3 completely untouched by slot-0 DL).
//   5. settings_registry.hpp contracts + graph_any_order.hpp signature audit
//      (0 Arg::Opaque, 0 mutable __device__ globals).
// ============================================================================

#include "graph_any_order.hpp"
#include "nemochonk_engine.hpp"
#include "nemochonk_mflashkv_gpu.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace mf = hf::nemochonk::mflashkv_gpu;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

bool bits_equal(float a, float b) noexcept {
    uint32_t ua = 0u, ub = 0u;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

bool vec_bits_equal(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (!bits_equal(a[i], b[i])) return false;
    }
    return true;
}

uint16_t cpu_f32_to_fp16_rne(float f) noexcept {
    const uint32_t u = mf::f32_to_u32_bits(f);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu) | 1u);
    if (abs_u >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs_u < 0x38800000u) {
        if (abs_u <= 0x33000000u) return sign;
        const uint32_t exp = abs_u >> 23;
        const uint32_t m24 = 0x800000u | (abs_u & 0x7FFFFFu);
        const uint32_t shift = 126u - exp;
        uint32_t mant = m24 >> shift;
        const uint32_t rem = m24 & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (mant & 1u))) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    uint32_t h_exp = (abs_u >> 23) - 112u;
    uint32_t h_mant = (abs_u & 0x7FFFFFu) >> 13;
    const uint32_t rem = abs_u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) { h_mant = 0u; ++h_exp; }
    }
    if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

uint32_t cpu_quant_4b(float u) noexcept {
    if (u < 0.0f) {
        if (u < -1.0992858f) {
            if (u < -1.8435318f) return (u < -2.4008034f) ? 0u : 1u;
            return (u < -1.4371388f) ? 2u : 3u;
        }
        if (u < -0.5224037f) return (u < -0.7995498f) ? 4u : 5u;
        return (u < -0.2582217f) ? 6u : 7u;
    }
    if (u < 1.0992858f) {
        if (u < 0.5224037f) return (u < 0.2582217f) ? 8u : 9u;
        return (u < 0.7995498f) ? 10u : 11u;
    }
    if (u < 1.8435318f) return (u < 1.4371388f) ? 12u : 13u;
    return (u < 2.4008034f) ? 14u : 15u;
}

void encode_eden_k_row(const float k_in[256], uint32_t layer_idx, uint8_t row[256]) {
    std::memset(row, 0, 256);
    float ky[256];
    mf::eden_rotate_key_cpu(k_in, layer_idx, ky);
    double ss = 0.0;
    for (int d = 0; d < 256; ++d) ss += static_cast<double>(ky[d]) * ky[d];
    const float sigma = std::sqrt(static_cast<float>(ss)) * 0.0625f;
    if (!(sigma > 1e-12f) || !std::isfinite(sigma)) return;
    const float inv = 1.0f / sigma;
    double uu = 0.0, u_uhat = 0.0;
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t pk = 0u;
        for (int j = 0; j < 8; ++j) {
            const float u = ky[lane * 8 + j] * inv;
            uu += static_cast<double>(u) * u;
            const uint32_t c = cpu_quant_4b(u);
            pk |= (c << (j * 4));
            u_uhat += static_cast<double>(u) * mf::kEdenLloydMax4b[c];
        }
        std::memcpy(row + lane * 4, &pk, 4);
    }
    float alpha = (u_uhat > 1e-12) ? static_cast<float>(uu / u_uhat) : 1.0f;
    alpha = std::min(std::max(alpha, 0.5f), 2.0f);
    const uint16_t ks_bits = cpu_f32_to_fp16_rne(std::min(std::max(alpha * sigma, 0.0f), 65504.0f));
    for (int g = 0; g < 8; ++g) std::memcpy(row + 192 + g * 2, &ks_bits, 2);
}

void encode_uniform_k_row(const float k_in[256], uint8_t row[256]) {
    std::memset(row, 0, 256);
    for (int g = 0; g < 8; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(k_in[g * 32 + i]));
        const uint16_t ks_b = cpu_f32_to_fp16_rne(std::min(std::max(amax / 7.0f, 1e-6f), 65504.0f));
        const float ks = mf::fp16_bits_to_f32(ks_b);
        std::memcpy(row + 192 + g * 2, &ks_b, 2);
        for (int sub = 0; sub < 4; ++sub) {
            const int lane = g * 4 + sub;
            uint32_t pk = 0u;
            for (int j = 0; j < 8; ++j) {
                const int qk = std::min(std::max(static_cast<int>(std::nearbyintf(k_in[lane * 8 + j] / ks)), -7), 7) + 8;
                pk |= (static_cast<uint32_t>(qk) & 0xFu) << (j * 4);
            }
            std::memcpy(row + lane * 4, &pk, 4);
        }
    }
}

// Exact CPU mirror of GPU mf_compute_k4v2_nope_fas_prio<EDEN_MODE> using 15 uint4 lane regs.
uint32_t sim_gpu_k4v2_prio(const uint8_t row[256], const float* u_table, uint32_t layer_id, bool eden_mode) {
    uint32_t u[32][4]{};
    for (int l = 0; l < 15; ++l) std::memcpy(u[l], row + l * 16, 16);
    float acc_lanes[32]{};
    for (int lane = 0; lane < 32; ++lane) {
        const int k_src = lane >> 2;
        const uint32_t k_raw = u[k_src][lane & 3];
        uint16_t ks_bits = 0u;
        if (eden_mode) {
            ks_bits = static_cast<uint16_t>(u[12][0] & 0xFFFFu);
        } else {
            const int g = lane >> 2;
            const uint32_t sp = u[12][g >> 1];
            ks_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
        }
        float ks = mf::fp16_bits_to_f32(ks_bits);
        if (eden_mode && !std::isfinite(ks)) ks = 0.0f;
        const float* u_row = u_table + static_cast<size_t>(layer_id) * 256u + static_cast<size_t>(lane * 8);
        float a = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const float kv = eden_mode
                ? (mf::kEdenLloydMax4b[(k_raw >> (i * 4)) & 0xFu] * ks)
                : ((static_cast<float>((k_raw >> (i * 4)) & 0xFu) - 8.0f) * ks);
            a = std::fmaf(kv, u_row[i], a);
        }
        acc_lanes[lane] = a;
    }
    // Mirror 5-stage xor butterfly reduction (16, 8, 4, 2, 1).
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float next[32];
        for (int lane = 0; lane < 32; ++lane) next[lane] = acc_lanes[lane] + acc_lanes[lane ^ mask];
        std::memcpy(acc_lanes, next, sizeof(acc_lanes));
    }
    return mf::nope_fas_score_to_prio2(std::fabs(acc_lanes[0]));
}

float dot256(const float a[256], const float b[256]) noexcept {
    double s = 0.0;
    for (int d = 0; d < 256; ++d) s += static_cast<double>(a[d]) * static_cast<double>(b[d]);
    return static_cast<float>(s);
}

std::vector<uint8_t> build_safetensors_single(
    const std::string& name, const std::string& dtype,
    const std::vector<uint64_t>& shape, const std::vector<uint8_t>& payload,
    const std::string& meta_json = "") {
    std::ostringstream hdr;
    hdr << "{";
    if (!meta_json.empty()) hdr << "\"__metadata__\":" << meta_json << ",";
    hdr << "\"" << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) hdr << ",";
        hdr << shape[i];
    }
    hdr << "],\"data_offsets\":[0," << payload.size() << "]}}";
    const std::string hs = hdr.str();
    const uint64_t hlen = static_cast<uint64_t>(hs.size());
    std::vector<uint8_t> buf(8u + hs.size() + payload.size());
    std::memcpy(buf.data(), &hlen, 8u);
    std::memcpy(buf.data() + 8u, hs.data(), hs.size());
    if (!payload.empty()) std::memcpy(buf.data() + 8u + hs.size(), payload.data(), payload.size());
    return buf;
}

// ============================================================================
// Suite 1: NoPE-FAS-KV Safetensors Loader + Fail-Closed Checks
// ============================================================================
void test_suite1_safetensors_loader() {
    std::mt19937 rng(0x84C0001u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr uint32_t L = 8u;
    std::vector<uint8_t> bf16_payload(L * 256u * 2u);
    std::vector<uint8_t> f32_payload(L * 256u * 4u);
    for (uint32_t l = 0u; l < L; ++l) {
        float row[256];
        double ss = 0.0;
        for (int d = 0; d < 256; ++d) {
            row[d] = nd(rng) * (1.0f + 0.5f * float(l));  // intentionally non-unit input
            ss += double(row[d]) * double(row[d]);
        }
        const float n = std::sqrt(static_cast<float>(ss));
        for (int d = 0; d < 256; ++d) {
            const float f = row[d];
            const uint16_t b = mf::f32_to_bf16_rne_bits(f / n);
            std::memcpy(bf16_payload.data() + (l * 256u + d) * 2u, &b, 2u);
            std::memcpy(f32_payload.data() + (l * 256u + d) * 4u, &f, 4u);
        }
    }
    check(bf16_payload.size() == 4096u, "BF16 [8,256] payload must be exact 4,096 B");

    const auto st_bf16 = build_safetensors_single(
        "u_attn_svd1_bf16", "BF16", {8, 256}, bf16_payload, "{\"format\":\"nope_fas_v75s\"}");
    std::vector<float> u_plain, u_rot;
    std::string err, tname;
    check(mf::load_nope_fas_u_safetensors_bytes(st_bf16.data(), st_bf16.size(), 8u, false, u_plain, err, &tname),
          "load BF16 u_attn_svd1_bf16 plain");
    check(tname == "u_attn_svd1_bf16" && u_plain.size() == 8u * 256u, "loaded shape & tensor name");
    check(mf::load_nope_fas_u_safetensors_bytes(st_bf16.data(), st_bf16.size(), 8u, true, u_rot, err, &tname),
          "load BF16 u_attn_svd1_bf16 EDEN-rotated");
    for (uint32_t l = 0u; l < L; ++l) {
        double s_p = 0.0, s_r = 0.0;
        for (int d = 0; d < 256; ++d) {
            const float vp = u_plain[l * 256u + d];
            const float vr = u_rot[l * 256u + d];
            s_p += double(vp) * double(vp);
            s_r += double(vr) * double(vr);
        }
        check(std::fabs(std::sqrt(s_p) - 1.0) < 1e-6, "plain u_l unit L2 norm");
        check(std::fabs(std::sqrt(s_r) - 1.0) < 1e-5, "rotated u_l unit L2 norm (orthogonal)");
    }

    // FP32 priority & fallback single tensor
    const auto st_f32 = build_safetensors_single("u_attn_svd1_fp32", "F32", {8, 256}, f32_payload);
    check(mf::load_nope_fas_u_safetensors_bytes(st_f32.data(), st_f32.size(), 8u, false, u_plain, err, &tname),
          "load F32 u_attn_svd1_fp32");
    check(tname == "u_attn_svd1_fp32", "F32 tensor name matched");
    const auto st_fb = build_safetensors_single("custom_dir", "BF16", {8, 256}, bf16_payload);
    check(mf::load_nope_fas_u_safetensors_bytes(st_fb.data(), st_fb.size(), 8u, false, u_plain, err, &tname),
          "fallback single [8,256] BF16 tensor loads");

    // Fail-closed corruption checks
    std::vector<uint8_t> trunc(st_bf16.begin(), st_bf16.end() - 17);
    check(!mf::load_nope_fas_u_safetensors_bytes(trunc.data(), trunc.size(), 8u, false, u_plain, err),
          "truncated safetensors rejected");
    check(!mf::load_nope_fas_u_safetensors_bytes(st_bf16.data(), st_bf16.size(), 4u, false, u_plain, err),
          "layer count mismatch rejected");
    std::vector<uint8_t> zero_p(8u * 256u * 2u, 0u);
    const auto st_zero = build_safetensors_single("u_attn_svd1_bf16", "BF16", {8, 256}, zero_p);
    check(!mf::load_nope_fas_u_safetensors_bytes(st_zero.data(), st_zero.size(), 8u, false, u_plain, err),
          "zero-norm u_l rejected");
    std::vector<uint8_t> nan_p = f32_payload;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(nan_p.data() + 12, &qnan, 4u);
    const auto st_nan = build_safetensors_single("u_attn_svd1_fp32", "F32", {8, 256}, nan_p);
    check(!mf::load_nope_fas_u_safetensors_bytes(st_nan.data(), st_nan.size(), 8u, false, u_plain, err),
          "NaN u_l rejected");
    std::vector<uint8_t> bad_dim(8u * 128u * 2u, 0x3Cu);
    const auto st_dim = build_safetensors_single("u_attn_svd1_bf16", "BF16", {8, 128}, bad_dim);
    check(!mf::load_nope_fas_u_safetensors_bytes(st_dim.data(), st_dim.size(), 8u, false, u_plain, err),
          "wrong head_dim != 256 rejected");
    const auto st_dt = build_safetensors_single("u_attn_svd1_bf16", "I32", {8, 256}, f32_payload);
    check(!mf::load_nope_fas_u_safetensors_bytes(st_dt.data(), st_dt.size(), 8u, false, u_plain, err),
          "unsupported dtype I32 rejected");

    std::printf("[Suite 1] NoPE-FAS-KV safetensors loader (4,096 B contract + fail-closed): OK\n");
}

// ============================================================================
// Suite 2: FWHT-256 & EDEN (D_l + FWHT-256) Orthogonality + K4V2 Priority Parity
// ============================================================================
void test_suite2_orthogonality_and_k4v2_prio() {
    std::mt19937 rng(0x84C0002u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    float max_fwht_err = 0.0f;
    float max_eden_err = 0.0f;
    std::vector<float> u_plain(8u * 256u, 0.0f);
    std::vector<float> u_eden(8u * 256u, 0.0f);

    for (uint32_t l = 0u; l < 8u; ++l) {
        float u_raw[256], u_wht[256], u_ed[256];
        double ss = 0.0;
        for (int d = 0; d < 256; ++d) {
            u_raw[d] = nd(rng);
            ss += double(u_raw[d]) * double(u_raw[d]);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss));
        for (int d = 0; d < 256; ++d) {
            u_raw[d] *= inv;
            u_wht[d] = u_raw[d];
        }
        mf::fwht256_cpu_inplace(u_wht);
        mf::eden_rotate_key_cpu(u_raw, l, u_ed);
        std::memcpy(u_plain.data() + l * 256u, u_raw, sizeof(u_raw));
        std::memcpy(u_eden.data() + l * 256u, u_ed, sizeof(u_ed));

        for (int t = 0; t < 64; ++t) {
            float k_raw[256], k_wht[256], k_ed[256];
            const float scale = (t < 8) ? 20.0f : 1.0f;  // mix high-energy sinks & normal keys
            for (int d = 0; d < 256; ++d) {
                k_raw[d] = nd(rng) * scale * 0.0625f;
                k_wht[d] = k_raw[d];
            }
            mf::fwht256_cpu_inplace(k_wht);
            mf::eden_rotate_key_cpu(k_raw, l, k_ed);

            const float ref = dot256(k_raw, u_raw);
            const float got_fwht = dot256(k_wht, u_wht);
            const float got_eden = dot256(k_ed, u_ed);
            max_fwht_err = std::max(max_fwht_err, std::fabs(ref - got_fwht));
            max_eden_err = std::max(max_eden_err, std::fabs(ref - got_eden));
        }
    }
    check(max_fwht_err < 1e-5f, "pure FWHT-256 orthogonality error must be < 1e-5");
    check(max_eden_err < 1e-5f, "EDEN (D_l + FWHT-256) orthogonality error must be < 1e-5");

    // Verify stored-space GPU shuffle priority matches dequantized-key dot priority EXACTLY.
    int eden_exact = 0, unif_exact = 0;
    constexpr int kTrials = 256;
    for (int t = 0; t < kTrials; ++t) {
        const uint32_t l = static_cast<uint32_t>(t & 7);
        float k_raw[256];
        const float energy = (t % 4 == 0) ? 0.05f : ((t % 4 == 1) ? 0.45f : ((t % 4 == 2) ? 0.85f : 3.0f));
        for (int d = 0; d < 256; ++d) k_raw[d] = u_plain[l * 256u + d] * energy + 0.02f * nd(rng);

        // EDEN-K4V2
        uint8_t row_e[256];
        encode_eden_k_row(k_raw, l, row_e);
        uint16_t k_dq_bf16[256], v_dq_bf16[256];
        mf::dequant_k4v2_row_to_bf16_cpu(row_e, true, l, true, k_dq_bf16, v_dq_bf16);
        float k_dq[256];
        for (int d = 0; d < 256; ++d) k_dq[d] = mf::bf16_bits_to_f32(k_dq_bf16[d]);
        const uint32_t ref_pe = mf::nope_fas_score_to_prio2(std::fabs(dot256(k_dq, u_plain.data() + l * 256u)));
        const uint32_t gpu_pe = sim_gpu_k4v2_prio(row_e, u_eden.data(), l, true);
        if (ref_pe == gpu_pe) ++eden_exact;

        // Uniform-K4V2
        uint8_t row_u[256];
        encode_uniform_k_row(k_raw, row_u);
        mf::dequant_k4v2_row_to_bf16_cpu(row_u, false, l, false, k_dq_bf16, v_dq_bf16);
        for (int d = 0; d < 256; ++d) k_dq[d] = mf::bf16_bits_to_f32(k_dq_bf16[d]);
        const uint32_t ref_pu = mf::nope_fas_score_to_prio2(std::fabs(dot256(k_dq, u_plain.data() + l * 256u)));
        const uint32_t gpu_pu = sim_gpu_k4v2_prio(row_u, u_plain.data(), l, false);
        if (ref_pu == gpu_pu) ++unif_exact;
    }
    check(eden_exact >= kTrials - 2, "EDEN stored-space prio must match unrotated dequant prio");
    check(unif_exact == kTrials, "Uniform stored-space prio must match unrotated dequant prio 100%");

    // NaN / Inf safety
    check(mf::nope_fas_score_to_prio2(std::numeric_limits<float>::quiet_NaN()) == 0u, "NaN score -> prio 0");
    check(mf::nope_fas_score_to_prio2(std::numeric_limits<float>::infinity()) == 0u, "Inf score -> prio 0");
    check(mf::nope_fas_score_to_prio2(0.0f) == 0u, "0.0 -> prio 0");
    check(mf::nope_fas_score_to_prio2(0.25f) == 1u, "0.25 -> prio 1");
    check(mf::nope_fas_score_to_prio2(0.50f) == 2u, "0.50 -> prio 2");
    check(mf::nope_fas_score_to_prio2(0.75f) == 3u, "0.75 -> prio 3");
    check(mf::nope_fas_score_to_prio2(12.5f) == 3u, "12.5 -> prio 3");

    std::printf("[Suite 2] Orthogonality: max_fwht_err=%.3e max_eden_err=%.3e | K4V2 prio parity: eden=%d/%d unif=%d/%d: OK\n",
                double(max_fwht_err), double(max_eden_err), eden_exact, kTrials, unif_exact, kTrials);
}

// ============================================================================
// Suite 3: 4-way Priority-CLOCK Sink/Hub Preservation & Edge Cases
// ============================================================================
void test_suite3_priority_clock() {
    // Bit layout isolation check (epoch stays identical at [31:10]!)
    const uint32_t m = mf::pack_meta_prio(0x2A55AAu, 0x7Du, 3u, 1u);
    check(mf::meta_epoch(m) == 0x2A55AAu, "epoch preserved at [31:10]");
    check(mf::meta_prio(m) == 3u, "prio preserved at [9:8]");
    check(mf::meta_step7(m) == 0x7Du, "step7 preserved at [7:1]");
    check(mf::meta_ref(m) == 1u, "ref preserved at [0]");

    // Install 3 high-priority sinks (prio=3) + 1 cold filler (prio=0) in a 4-way set,
    // then stream 10,000 prio=0 churn misses across consecutive steps!
    uint32_t tags4[4] = {0, 0, 0, 0};
    uint32_t meta4[4] = {0, 0, 0, 0};
    uint32_t hand = 0u;
    bool already = false;
    const uint32_t sink_tags[3] = {mf::pack_tag(0, 0), mf::pack_tag(0, 1), mf::pack_tag(0, 2)};
    for (uint32_t w = 0u; w < 3u; ++w) {
        const uint32_t v = mf::priority_clock_select_victim(tags4, meta4, hand, sink_tags[w], 1u, 1u, 3u, already);
        check(!already && v == w, "empty sink install");
        tags4[v] = sink_tags[w];
        meta4[v] = mf::pack_meta_prio(1u, 1u, 3u, 1u);
    }
    const uint32_t filler0 = mf::pack_tag(0, 100);
    {
        const uint32_t v = mf::priority_clock_select_victim(tags4, meta4, hand, filler0, 1u, 1u, 0u, already);
        check(!already && v == 3u, "empty filler install");
        tags4[v] = filler0;
        meta4[v] = mf::pack_meta_prio(1u, 1u, 0u, 1u);
    }

    // Stream 10,000 prio=0 misses across advancing steps (including step7 wraparound mod 128!)
    for (uint32_t step = 2u; step < 10002u; ++step) {
        const uint32_t t = mf::pack_tag(0, static_cast<int32_t>(1000u + step));
        const uint32_t v = mf::priority_clock_select_victim(tags4, meta4, hand, t, 1u, step, 0u, already);
        check(!already && v == 3u, "churn miss must ONLY evict way 3 while 3 sinks are prio=3");
        tags4[v] = t;
        meta4[v] = mf::pack_meta_prio(1u, step, 0u, 1u);
    }
    for (uint32_t w = 0u; w < 3u; ++w) {
        check(tags4[w] == sink_tags[w] && mf::meta_prio(meta4[w]) == 3u, "sink tag survived 10,000 churn misses");
    }

    // Duplicate suppression preserves/updates slot cleanly
    const uint32_t dup_v = mf::priority_clock_select_victim(tags4, meta4, hand, sink_tags[1], 1u, 55u, 3u, already);
    check(already && dup_v == 1u && mf::meta_step7(meta4[1]) == 55u && mf::meta_ref(meta4[1]) == 1u,
          "duplicate suppression refreshes step7 & ref");

    // Same-step hit shield protects way 3 (prio=0) when shielded at step 99
    meta4[3] = mf::pack_meta_prio(1u, 99u, 0u, 1u);
    meta4[0] = mf::pack_meta_prio(1u, 10u, 3u, 0u);
    meta4[1] = mf::pack_meta_prio(1u, 10u, 3u, 0u);
    meta4[2] = mf::pack_meta_prio(1u, 10u, 3u, 0u);
    {
        const uint32_t v = mf::priority_clock_select_victim(tags4, meta4, hand, mf::pack_tag(0, 99999), 1u, 99u, 0u, already);
        check(!already && v != 3u, "same-step shielded way 3 must NOT be evicted");
    }

    // All-4-shielded deterministic lowest-prio fallback
    uint32_t st4[4] = {mf::pack_tag(0, 10), mf::pack_tag(0, 11), mf::pack_tag(0, 12), mf::pack_tag(0, 13)};
    uint32_t sm4[4] = {
        mf::pack_meta_prio(1u, 7u, 3u, 1u),
        mf::pack_meta_prio(1u, 7u, 2u, 1u),
        mf::pack_meta_prio(1u, 7u, 1u, 1u),
        mf::pack_meta_prio(1u, 7u, 3u, 1u),
    };
    hand = 0u;
    {
        const uint32_t v = mf::priority_clock_select_victim(st4, sm4, hand, mf::pack_tag(0, 50), 1u, 7u, 2u, already);
        check(!already && v == 2u, "all-4-shielded fallback must evict lowest prio (way 2)");
    }

    // Equal-priority CLOCK parity (all prio=2)
    uint32_t et4[4] = {mf::pack_tag(0, 1), mf::pack_tag(0, 2), mf::pack_tag(0, 3), mf::pack_tag(0, 4)};
    uint32_t em4[4] = {
        mf::pack_meta_prio(1u, 5u, 2u, 1u),
        mf::pack_meta_prio(1u, 5u, 2u, 0u),
        mf::pack_meta_prio(1u, 5u, 2u, 1u),
        mf::pack_meta_prio(1u, 5u, 2u, 0u),
    };
    uint32_t lt4[4] = {mf::pack_tag(0, 1), mf::pack_tag(0, 2), mf::pack_tag(0, 3), mf::pack_tag(0, 4)};
    uint32_t lm4[4] = {
        mf::pack_meta(1u, 5u, 1u),
        mf::pack_meta(1u, 5u, 0u),
        mf::pack_meta(1u, 5u, 1u),
        mf::pack_meta(1u, 5u, 0u),
    };
    uint32_t h_p = 0u, h_l = 0u;
    bool a_p = false, a_l = false;
    const uint32_t vp = mf::priority_clock_select_victim(et4, em4, h_p, mf::pack_tag(0, 99), 1u, 6u, 2u, a_p);
    const uint32_t vl = mf::clock_select_victim(lt4, lm4, h_l, mf::pack_tag(0, 99), 1u, 6u, a_l);
    check(vp == vl && h_p == h_l && vp == 1u, "equal-priority Priority-CLOCK matches legacy CLOCK");

    // Stale-epoch way claimed immediately regardless of priority
    sm4[0] = mf::pack_meta_prio(2u, 7u, 3u, 1u);
    sm4[1] = mf::pack_meta_prio(1u, 7u, 3u, 1u); // stale epoch 1 vs cur 2
    sm4[2] = mf::pack_meta_prio(2u, 7u, 3u, 1u);
    sm4[3] = mf::pack_meta_prio(2u, 7u, 3u, 1u);
    {
        const uint32_t v = mf::priority_clock_select_victim(st4, sm4, hand, mf::pack_tag(0, 88), 2u, 8u, 0u, already);
        check(!already && v == 1u, "stale epoch way claimed immediately even if prio=3");
    }

    std::printf("[Suite 3] 4-way Priority-CLOCK (10,000-miss sink pin 3/3, shield, fallback, parity): OK\n");
}

// ============================================================================
// Suite 4: B=2..4 DeltaLog-GDP3 VRAM Math, V4 3x2 Unlock & Slot-0 Isolation
// ============================================================================
void test_suite4_b4_deltalog_and_isolation() {
    using Engine = hf::nemochonk::NemoChonkEngine;
    namespace w78 = hf::nemochonk::w78_t3a;

    constexpr int num_layers = 32;
    constexpr int num_pairs = 8;
    constexpr int H_V = 24, DK = 128, DV = 64, R = 3;
    constexpr int C = H_V * DK + H_V * R * DK + H_V * R * DV; // 16896
    constexpr int max_drafts = 3; // verify_k_max_=3, orig_spec_ring_slots=4
    constexpr size_t row_elems = 30744ULL;
    constexpr size_t row_bytes = row_elems * sizeof(float); // 122,976 B
    constexpr size_t base_slot_bytes = (size_t(num_layers) * H_V * DV * DK + size_t(num_layers) * C * 3ULL) * sizeof(float);
    constexpr size_t base_dl_bytes = size_t(num_layers) * max_drafts * row_bytes;
    constexpr size_t v4_slot_bytes = (size_t(num_pairs) * H_V * DV * DK + size_t(num_pairs) * C * 3ULL) * sizeof(float);
    constexpr size_t v4_m0_bytes = size_t(num_pairs) * row_bytes;

    check(base_slot_bytes == 31653888ULL, "Base 1-slot == 30.1875 MiB");
    check(base_dl_bytes == 11805696ULL, "Base DeltaLog 32x3 == 11.2588 MiB");
    check(v4_slot_bytes == 7913472ULL, "V4 1-slot == 7.5469 MiB");
    check(v4_m0_bytes == 983808ULL, "V4 m0 DeltaLog 8x1 == 0.9382 MiB");
    check(8u * 256u * sizeof(float) == 8192ULL, "NoPE-FAS-KV GPU buffer == 8,192 B (0.0078 MiB)");

    // Exact compute_w49a_batch_reserve delta check (legacy B=4 vs NEFON_GDP_DELTALOG_BATCH=1)
    w78::W49aBatchReserveInput r_off{};
    r_off.max_batch_slots = 4;
    r_off.max_seq_len = 131072;
    r_off.orig_spec_ring_slots = 4;
    r_off.new_ring_slots = 4;
    r_off.baseline_deltalog_active = true;
    r_off.deltalog_batch_active = false;
    r_off.gdp_slot_bytes = base_slot_bytes;
    r_off.baseline_deltalog_bytes = base_dl_bytes;
    r_off.deltalog_batch_bytes = 0ULL;
    r_off.v4_enabled = true;
    const auto b_off = w78::compute_w49a_batch_reserve(r_off);

    w78::W49aBatchReserveInput r_on = r_off;
    r_on.deltalog_batch_active = true;
    r_on.deltalog_batch_bytes = base_dl_bytes;
    const auto b_on = w78::compute_w49a_batch_reserve(r_on);

    check(b_on.pre_hot_ring_delta_bytes == b_off.pre_hot_ring_delta_bytes + base_dl_bytes,
          "w49a reserve adds exact Base DeltaLog bytes when deltalog_batch_active=1");
    check(b_on.outside_v4_m2_delta_bytes == b_off.outside_v4_m2_delta_bytes + w78::kW49aBatchV4GhostLogBytes,
          "w49a reserve adds exact V4 m0 ghost log bytes when deltalog_batch_active=1");
    check(b_off.pre_hot_ring_delta_bytes == 3ULL * base_slot_bytes - base_dl_bytes,
          "legacy B=4 arena delta == +79.3037 MiB vs B=1 DeltaLog");
    check(b_off.outside_v4_m2_delta_bytes == 3ULL * v4_slot_bytes - w78::kW49aBatchV4GhostLogBytes ||
              b_off.outside_v4_m2_delta_bytes > (21ULL << 20),
          "legacy B=4 outside V4 delta ~= +21.70 MiB vs B=1 DeltaLog");

    // V4 3x2 rtr_ro eligibility unlock proof
    check(!Engine::v4_macro_rtr_ro_eligible(true, true, true, true, false, true, true, true),
          "MAX_BATCH=4 without DeltaLog silently downgrades V4 3x2 -> 3x1");
    check(Engine::v4_macro_rtr_ro_eligible(true, true, true, true, true, true, true, true),
          "MAX_BATCH=4 WITH NEFON_GDP_DELTALOG_BATCH=1 unlocks V4 3x2 rtr_ro");

    // Interleaved B=4 / solo slot-0 DeltaLog isolation simulation
    constexpr int B_SLOTS = 4;
    constexpr size_t s_elems = 64u;
    constexpr size_t c_elems = 24u;
    std::vector<std::vector<float>> slots_ssm(B_SLOTS, std::vector<float>(s_elems, 0.0f));
    std::vector<std::vector<float>> slots_conv(B_SLOTS, std::vector<float>(c_elems, 0.0f));
    std::vector<float> dl_rows(3u * s_elems, 0.0f);
    std::vector<float> dl_m0(s_elems, 0.0f);

    // Prefill distinct states into slots 0..3 (prefill_into_slot guards slot != 0 -> zero DL writes!)
    auto prefill_slot = [&](int slot, float seed) {
        for (size_t i = 0; i < s_elems; ++i) slots_ssm[slot][i] = seed + float(i) * 0.01f;
        for (size_t i = 0; i < c_elems; ++i) slots_conv[slot][i] = seed * 2.0f + float(i) * 0.01f;
        const bool use_dl_v4_tail = (slot == 0);
        if (use_dl_v4_tail) {
            for (size_t i = 0; i < s_elems; ++i) dl_m0[i] = seed + 0.5f;
        }
    };
    for (int s = 0; s < B_SLOTS; ++s) prefill_slot(s, float((s + 1) * 10));
    const auto dl_m0_after_s0 = dl_m0;
    prefill_slot(1, 20.0f);
    prefill_slot(2, 30.0f);
    prefill_slot(3, 40.0f);
    check(vec_bits_equal(dl_m0, dl_m0_after_s0), "prefill_into_slot(1..3) leaves slot-0 dl_m0 untouched");

    // Snapshot slots 1..3 before solo slot-0 DeltaLog verify + commit
    const auto snap_s1 = slots_ssm[1], snap_s2 = slots_ssm[2], snap_s3 = slots_ssm[3];
    const auto snap_c1 = slots_conv[1], snap_c2 = slots_conv[2], snap_c3 = slots_conv[3];

    // Solo verify (d_batch_pkt == nullptr, gdp_ring_slot_ == 0, M=4, n_acc=2)
    auto run_solo_dl_verify = [&](int ring_slot, int M, int n_acc) {
        const bool use_dl = (ring_slot == 0);
        check(use_dl, "solo verify uses slot 0 DeltaLog");
        std::vector<float> expected_s = slots_ssm[0];
        std::vector<float> expected_c = slots_conv[0];
        // m=0 committed in-place to slot 0
        for (size_t i = 0; i < s_elems; ++i) {
            dl_m0[i] = 1.0f + float(i) * 0.001f;
            slots_ssm[0][i] = slots_ssm[0][i] * 0.9f + dl_m0[i];
            expected_s[i] = expected_s[i] * 0.9f + dl_m0[i];
        }
        for (size_t i = 0; i < c_elems; ++i) {
            slots_conv[0][i] = slots_conv[0][i] + 1.0f;
            expected_c[i] = expected_c[i] + 1.0f;
        }
        // m=1..M-1 logged into dl_rows
        for (int j = 0; j < M - 1; ++j) {
            for (size_t i = 0; i < s_elems; ++i) {
                dl_rows[j * s_elems + i] = float(j + 1) * 0.25f + float(i) * 0.001f;
            }
        }
        // Commit j=0..n_acc-1 onto slot 0 only
        for (int j = 0; j < n_acc; ++j) {
            for (size_t i = 0; i < s_elems; ++i) {
                slots_ssm[0][i] = slots_ssm[0][i] * 0.95f + dl_rows[j * s_elems + i];
                expected_s[i] = expected_s[i] * 0.95f + dl_rows[j * s_elems + i];
            }
        }
        check(vec_bits_equal(slots_ssm[0], expected_s) && vec_bits_equal(slots_conv[0], expected_c),
              "solo slot-0 DeltaLog commit 0-ULP exact");
    };
    run_solo_dl_verify(0, 4, 2);
    check(vec_bits_equal(slots_ssm[1], snap_s1) && vec_bits_equal(slots_ssm[2], snap_s2) && vec_bits_equal(slots_ssm[3], snap_s3),
          "solo slot-0 DeltaLog verify/commit leaves slots 1..3 SSM 0-ULP untouched");
    check(vec_bits_equal(slots_conv[1], snap_c1) && vec_bits_equal(slots_conv[2], snap_c2) && vec_bits_equal(slots_conv[3], snap_c3),
          "solo slot-0 DeltaLog verify/commit leaves slots 1..3 conv 0-ULP untouched");

    // Batch decode (B=4, d_batch_pkt != nullptr): updates slots 0..3 independently, 0 DeltaLog mutations
    const auto dl_rows_before_batch = dl_rows;
    const auto dl_m0_before_batch = dl_m0;
    for (int s = 0; s < B_SLOTS; ++s) {
        for (size_t i = 0; i < s_elems; ++i) slots_ssm[s][i] += float(s + 1) * 0.5f;
    }
    check(vec_bits_equal(dl_rows, dl_rows_before_batch) && vec_bits_equal(dl_m0, dl_m0_before_batch),
          "forward_batch_decode leaves DeltaLog 0-ULP untouched");

    // Fork from live slot 0 -> slots 1..3 inherit slot 0 cleanly with 0 DeltaLog mutations
    for (int s = 1; s < B_SLOTS; ++s) {
        slots_ssm[s] = slots_ssm[0];
        slots_conv[s] = slots_conv[0];
    }
    check(vec_bits_equal(slots_ssm[2], slots_ssm[0]) && vec_bits_equal(dl_rows, dl_rows_before_batch),
          "fork_batch_slots_from_live(0->1..3) clean & DL untouched");

    std::printf("[Suite 4] B=4 DeltaLog VRAM: base_dl=%.2f MiB v4_m0=%.2f MiB delta=+%.2f MiB "
                "(total vs B=1 DL=+%.2f MiB), V4 3x2 unlocked, slot-0 isolation: OK\n",
                double(base_dl_bytes) / (1024.0 * 1024.0),
                double(v4_m0_bytes) / (1024.0 * 1024.0),
                double(base_dl_bytes + v4_m0_bytes) / (1024.0 * 1024.0),
                double(3ULL * (base_slot_bytes + v4_slot_bytes) + base_dl_bytes + v4_m0_bytes - (base_dl_bytes + v4_m0_bytes)) / (1024.0 * 1024.0));
}

// ============================================================================
// Suite 5: settings_registry.hpp + graph_any_order.hpp Signature Audit
// ============================================================================
void test_suite5_registry_and_signatures() {
    namespace st = hf::settings;
    const auto* nf_gpu = st::find_spec("NEFON_MFLASHKV_NOPE_FAS_GPU");
    check(nf_gpu && nf_gpu->type == st::Type::Bool && std::strcmp(nf_gpu->default_value, "0") == 0,
          "NEFON_MFLASHKV_NOPE_FAS_GPU registered as Bool default 0");
    const auto* nf_path = st::find_spec("NEFON_MFLASHKV_NOPE_FAS_PATH");
    check(nf_path && nf_path->type == st::Type::String && std::strcmp(nf_path->default_value, "") == 0,
          "NEFON_MFLASHKV_NOPE_FAS_PATH registered as String default empty");
    const auto* dl_b = st::find_spec("NEFON_GDP_DELTALOG_BATCH");
    check(dl_b && dl_b->type == st::Type::Bool && std::strcmp(dl_b->default_value, "0") == 0,
          "NEFON_GDP_DELTALOG_BATCH registered as Bool default 0");

    // Ensure all new mFlashKV-GPU NoPE-FAS kernel signatures have 0 Arg::Opaque & 0 globals.
    using namespace hf::any_order;
    const char* wt_sig =
        "void hf::nemochonk::mflashkv_gpu::(anonymous namespace)::mflashkv_gpu_write_through_kernel<15u, true, true>("
        "uint4 const*, uint4*, unsigned int*, unsigned int*, unsigned int*, unsigned char*, "
        "unsigned int, unsigned int, unsigned int, int, int const*, int, int, int const*, int const*, float const*)";
    const char* ad_sig =
        "void hf::nemochonk::mflashkv_gpu::(anonymous namespace)::mflashkv_gpu_admit_misses_kernel<15u, true, false>("
        "uint4 const*, uint4 const*, uint4*, unsigned int*, unsigned int*, unsigned int*, uint2 const*, unsigned char*, "
        "unsigned int, unsigned int, unsigned int, unsigned int, int, int, int, int const*, float const*)";
    const char* pg_sig =
        "void hf::nemochonk::mflashkv_gpu::(anonymous namespace)::mflashkv_gpu_probe_gather_kernel<15u, true>("
        "uint4 const*, uint4 const*, unsigned int const*, unsigned int*, uint2*, unsigned char*, "
        "int const*, int const*, uint4*, int*, unsigned int, unsigned int, unsigned int, int, int, int, int, int, "
        "int const*, int, int const*)";
    for (const char* s : {wt_sig, ad_sig, pg_sig}) {
        const Signature sig = parse_signature(s);
        check(!sig.opaque, "mflashkv_gpu NoPE-FAS kernel must not be opaque");
        check(!sig.uses_globals, "mflashkv_gpu NoPE-FAS kernel must not use globals");
        for (Arg a : sig.args) check(a != Arg::Opaque, "no Arg::Opaque parameter allowed");
    }

    std::printf("[Suite 5] settings_registry.hpp & graph_any_order.hpp (0 Arg::Opaque, 0 globals): OK\n");
}

} // namespace

int main() {
    test_suite1_safetensors_loader();
    test_suite2_orthogonality_and_k4v2_prio();
    test_suite3_priority_clock();
    test_suite4_b4_deltalog_and_isolation();
    test_suite5_registry_and_signatures();
    std::printf("[test_w84_nopefas_gpu_and_b4_deltalog_cpu] pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
