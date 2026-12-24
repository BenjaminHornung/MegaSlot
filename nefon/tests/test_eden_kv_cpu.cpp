// ============================================================================
// CPU Unit & Real-Dump Verification for EDEN-unbiased WHT K4V2 / K3V3 KV
// (nefon/include/nemochonk_eden_kv.hpp)
//
// Compile & run (WSL2, 0% GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -I/mnt/c/AI/pr-worktrees/feat-nemochonk/nefon/include
//       /mnt/c/AI/pr-worktrees/feat-nemochonk/nefon/tests/test_eden_kv_cpu.cpp
//       -o /tmp/test_eden_kv_cpu && /tmp/test_eden_kv_cpu
// ============================================================================

#include "nemochonk_eden_kv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace eden = hf::nemochonk::eden_kv;

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_pass;                                                          \
        } else {                                                               \
            ++g_fail;                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         (msg));                                               \
        }                                                                      \
    } while (0)

float dot256(const float* a, const float* b) noexcept {
    double s = 0.0;
    for (size_t i = 0u; i < eden::kHeadDim; ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(s);
}

double norm256(const float* a) noexcept {
    double s = 0.0;
    for (size_t i = 0u; i < eden::kHeadDim; ++i) {
        const double v = static_cast<double>(a[i]);
        s += v * v;
    }
    return std::sqrt(s);
}

// Baseline uniform midpoint WHT quantization (existing 192 B/tok K4V2 baseline)
void uniform_wht_quant_dequant(const float* x_raw,
                               const eden::RademacherSigns& signs,
                               int bits,
                               float* x_out) noexcept {
    std::array<float, eden::kHeadDim> y{};
    eden::rotate_vec(x_raw, signs, y.data());

    float max_abs = 0.0f;
    for (float v : y) {
        max_abs = std::max(max_abs, std::fabs(v));
    }
    if (!(max_abs > 1.0e-12f)) {
        std::memset(x_out, 0, eden::kHeadDim * sizeof(float));
        return;
    }

    const int n_levels = 1 << bits;
    const float q_min = -max_abs;
    const float step = (2.0f * max_abs) / static_cast<float>(n_levels);
    const float inv_step = 1.0f / step;

    for (size_t i = 0u; i < eden::kHeadDim; ++i) {
        int q = static_cast<int>(std::floor((y[i] - q_min) * inv_step));
        q = std::clamp(q, 0, n_levels - 1);
        y[i] = q_min + (static_cast<float>(q) + 0.5f) * step;
    }
    eden::unrotate_vec(y.data(), signs, x_out);
}

// ----------------------------------------------------------------------------
// Test 1: fwht_256 involution & Parseval norm preservation
// ----------------------------------------------------------------------------
void test_fwht_involution_and_parseval() {
    std::mt19937 rng(0x12345678u);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    double max_inv_err = 0.0;
    double max_norm_err = 0.0;
    double max_dot_err = 0.0;

    const auto signs = eden::make_rademacher_signs(3u, eden::kRoleKey);

    for (int t = 0; t < 200; ++t) {
        std::array<float, eden::kHeadDim> x{};
        std::array<float, eden::kHeadDim> q{};
        for (size_t i = 0u; i < eden::kHeadDim; ++i) {
            x[i] = dist(rng);
            q[i] = dist(rng);
        }

        const double n0 = norm256(x.data());
        std::array<float, eden::kHeadDim> y = x;
        eden::fwht_256(y.data());
        const double n1 = norm256(y.data());
        max_norm_err = std::max(max_norm_err, std::fabs(n1 - n0) / std::max(n0, 1.0));

        eden::fwht_256(y.data());
        for (size_t i = 0u; i < eden::kHeadDim; ++i) {
            max_inv_err = std::max(max_inv_err,
                                   static_cast<double>(std::fabs(y[i] - x[i])) / std::max(n0, 1.0));
        }

        std::array<float, eden::kHeadDim> xr{};
        std::array<float, eden::kHeadDim> qr{};
        eden::rotate_vec(x.data(), signs, xr.data());
        eden::rotate_query(q.data(), signs, qr.data());
        const double d0 = dot256(q.data(), x.data());
        const double d1 = dot256(qr.data(), xr.data());
        max_dot_err = std::max(max_dot_err, std::fabs(d1 - d0) / std::max(std::fabs(d0), 1.0));
    }

    std::printf("[Test 1] FWHT-256: max_inv_err=%.3e max_norm_err=%.3e max_dot_err=%.3e\n",
                max_inv_err, max_norm_err, max_dot_err);
    CHECK(max_inv_err < 1.0e-6, "fwht_256 involution error < 1e-6");
    CHECK(max_norm_err < 1.0e-6, "fwht_256 Parseval norm error < 1e-6");
    CHECK(max_dot_err < 1.0e-5, "rotate_vec inner-product preservation < 1e-5");
}

// ----------------------------------------------------------------------------
// Test 2: EDEN Unbiasedness Monte Carlo (10,000 vectors)
// |E[q . k_hat] - q . k| / |q . k| < 0.005
// ----------------------------------------------------------------------------
void test_unbiasedness_monte_carlo() {
    constexpr int kTrials = 10000;
    std::mt19937 rng(0xC0FFEE42u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const auto signs_k = eden::make_rademacher_signs(0u, eden::kRoleKey);
    const auto signs_v = eden::make_rademacher_signs(0u, eden::kRoleValue);

    double sum_ref = 0.0;
    double sum_k4 = 0.0;
    double sum_v2 = 0.0;
    double sum_q3 = 0.0;

    std::array<float, eden::kHeadDim> q{};
    for (size_t i = 0u; i < eden::kHeadDim; ++i) {
        q[i] = dist(rng);
    }

    for (int t = 0; t < kTrials; ++t) {
        std::array<float, eden::kHeadDim> x{};
        for (size_t i = 0u; i < eden::kHeadDim; ++i) {
            x[i] = dist(rng);
        }
        const double ref = static_cast<double>(dot256(q.data(), x.data()));
        // Align sign of dot product so cancellation does not mask multiplicative bias.
        const double sgn = (ref >= 0.0) ? 1.0 : -1.0;

        eden::EdenK4V2Slot slot{};
        std::array<float, eden::kHeadDim> k_hat{};
        std::array<float, eden::kHeadDim> v_hat{};
        std::array<float, eden::kHeadDim> q3_hat{};

        eden::pack_k4(x.data(), slot, signs_k);
        eden::unpack_k4(slot, signs_k, k_hat.data());

        eden::pack_v2(x.data(), slot, signs_v);
        eden::unpack_v2(slot, signs_v, v_hat.data());

        eden::eden_quant_dequant_3b(x.data(), signs_k, q3_hat.data());

        sum_ref += sgn * ref;
        sum_k4  += sgn * static_cast<double>(dot256(q.data(), k_hat.data()));
        sum_v2  += sgn * static_cast<double>(dot256(q.data(), v_hat.data()));
        sum_q3  += sgn * static_cast<double>(dot256(q.data(), q3_hat.data()));
    }

    const double bias_k4 = std::fabs(sum_k4 - sum_ref) / sum_ref;
    const double bias_v2 = std::fabs(sum_v2 - sum_ref) / sum_ref;
    const double bias_q3 = std::fabs(sum_q3 - sum_ref) / sum_ref;

    std::printf("[Test 2] Unbiasedness (10k): bias_k4=%.6f bias_v2=%.6f bias_q3=%.6f\n",
                bias_k4, bias_v2, bias_q3);
    CHECK(bias_k4 < 0.005, "EDEN K4 relative dot bias < 0.005");
    CHECK(bias_v2 < 0.005, "EDEN V2 relative dot bias < 0.005");
    CHECK(bias_q3 < 0.005, "EDEN 3b relative dot bias < 0.005");
}

// ----------------------------------------------------------------------------
// Test 3: dot_q_packed_k4 equivalence vs unpack_k4 + dot(q, k_hat)
// ----------------------------------------------------------------------------
void test_dot_q_packed_k4_equivalence() {
    std::mt19937 rng(0xBADC0DEu);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    const auto signs = eden::make_rademacher_signs(7u, eden::kRoleKey);

    double max_err = 0.0;
    for (int t = 0; t < 500; ++t) {
        std::array<float, eden::kHeadDim> q{};
        std::array<float, eden::kHeadDim> k{};
        for (size_t i = 0u; i < eden::kHeadDim; ++i) {
            q[i] = dist(rng);
            k[i] = dist(rng);
        }

        eden::EdenK4V2Slot slot{};
        eden::pack_k4(k.data(), slot, signs);

        std::array<float, eden::kHeadDim> k_hat{};
        eden::unpack_k4(slot, signs, k_hat.data());
        const float d_ref = dot256(q.data(), k_hat.data());

        std::array<float, eden::kHeadDim> q_rot{};
        eden::rotate_query(q.data(), signs, q_rot.data());
        const float d_fast = eden::dot_q_packed_k4(q_rot.data(), slot.k4.data(), slot.k_scale_eff);

        const double scale_norm = std::max(norm256(q.data()) * norm256(k_hat.data()), 1.0);
        const double rel = std::fabs(static_cast<double>(d_fast - d_ref)) / scale_norm;
        max_err = std::max(max_err, rel);
    }

    std::printf("[Test 3] dot_q_packed_k4 vs unpack+dot: max_rel_err=%.3e\n", max_err);
    CHECK(max_err < 1.0e-5, "dot_q_packed_k4 matches unpack_k4 + dot < 1e-5");
}

// ----------------------------------------------------------------------------
// Test 4: Pack/unpack determinism & bit-exact round-trip + chunk-centered V2
// ----------------------------------------------------------------------------
void test_pack_unpack_roundtrip() {
    std::mt19937 rng(0x55AA1122u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const auto signs_k = eden::make_rademacher_signs(2u, eden::kRoleKey);
    const auto signs_v = eden::make_rademacher_signs(2u, eden::kRoleValue);

    std::array<float, eden::kHeadDim> k{};
    for (size_t i = 0u; i < eden::kHeadDim; ++i) k[i] = dist(rng);

    eden::EdenK4V2Slot s1{};
    eden::pack_k4(k.data(), s1, signs_k);
    std::array<float, eden::kHeadDim> k_hat1{};
    eden::unpack_k4(s1, signs_k, k_hat1.data());

    // Re-packing the same vector must be bit-identical
    eden::EdenK4V2Slot s2{};
    eden::pack_k4(k.data(), s2, signs_k);
    CHECK(s1.k4 == s2.k4 && s1.k_scale_eff == s2.k_scale_eff,
          "K4 pack is bit-exact deterministic");

    // 3-bit pack/unpack round-trip must match eden_quant_dequant_3b bit-for-bit
    std::array<uint8_t, eden::kQ3PackedBytes> q3{};
    uint16_t q3_scale = 0u;
    eden::pack_3b(k.data(), q3.data(), &q3_scale, signs_k);
    std::array<float, eden::kHeadDim> q3_a{};
    std::array<float, eden::kHeadDim> q3_b{};
    eden::unpack_3b(q3.data(), q3_scale, signs_k, q3_a.data());
    eden::eden_quant_dequant_3b(k.data(), signs_k, q3_b.data());
    CHECK(q3_a == q3_b, "3-bit unpack matches eden_quant_dequant_3b bit-exactly");

    // Chunk-centered 2-bit V: strong shared mean must strictly lower L2 error
    constexpr size_t kChunkTok = 64u;
    std::array<float, eden::kHeadDim> shared_mean{};
    for (size_t d = 0u; d < eden::kHeadDim; ++d) {
        shared_mean[d] = 5.0f * dist(rng);
    }
    std::vector<float> v_chunk(kChunkTok * eden::kHeadDim);
    for (size_t t = 0u; t < kChunkTok; ++t) {
        for (size_t d = 0u; d < eden::kHeadDim; ++d) {
            v_chunk[t * eden::kHeadDim + d] = shared_mean[d] + 0.5f * dist(rng);
        }
    }

    std::vector<uint8_t> v2_plain(kChunkTok * eden::kV2PackedBytes);
    std::vector<uint16_t> s_plain(kChunkTok);
    std::vector<uint8_t> v2_ctr(kChunkTok * eden::kV2PackedBytes);
    std::vector<uint16_t> s_ctr(kChunkTok);
    std::array<uint16_t, eden::kHeadDim> mean_fp16{};

    eden::pack_v2_chunk_centered(v_chunk.data(), kChunkTok, v2_ctr.data(),
                                 s_ctr.data(), mean_fp16.data(), signs_v);

    double mse_plain = 0.0;
    double mse_ctr = 0.0;
    for (size_t t = 0u; t < kChunkTok; ++t) {
        const float* orig = v_chunk.data() + t * eden::kHeadDim;
        eden::pack_v2(orig, v2_plain.data() + t * eden::kV2PackedBytes, &s_plain[t], signs_v);

        std::array<float, eden::kHeadDim> vp{};
        std::array<float, eden::kHeadDim> vc{};
        eden::unpack_v2(v2_plain.data() + t * eden::kV2PackedBytes, s_plain[t], signs_v, vp.data());
        eden::unpack_v2_chunk_centered(v2_ctr.data() + t * eden::kV2PackedBytes,
                                       s_ctr[t], mean_fp16.data(), signs_v, vc.data());
        for (size_t d = 0u; d < eden::kHeadDim; ++d) {
            const double ep = static_cast<double>(vp[d] - orig[d]);
            const double ec = static_cast<double>(vc[d] - orig[d]);
            mse_plain += ep * ep;
            mse_ctr += ec * ec;
        }
    }

    std::printf("[Test 4] Chunk-centered V2: mse_plain=%.4f mse_centered=%.4f\n",
                mse_plain, mse_ctr);
    CHECK(mse_ctr < mse_plain * 0.25, "chunk-centered V2 slashes MSE on shared-mean chunk");
}

// ----------------------------------------------------------------------------
// Test 5: Outlier, zero, subnormal, and NaN/Inf safety
// ----------------------------------------------------------------------------
void test_edge_cases() {
    const auto signs = eden::make_rademacher_signs(1u, eden::kRoleKey);
    const std::array<float, 4> scales = {0.0f, 1.0e-8f, 1.0f, 1.0e4f};

    for (float sc : scales) {
        std::array<float, eden::kHeadDim> x{};
        for (size_t i = 0u; i < eden::kHeadDim; ++i) {
            x[i] = sc * ((i & 1u) ? 1.0f : -1.0f);
        }

        eden::EdenK4V2Slot slot{};
        std::array<float, eden::kHeadDim> kh{};
        std::array<float, eden::kHeadDim> vh{};
        std::array<float, eden::kHeadDim> q3h{};

        eden::pack_k4(x.data(), slot, signs);
        eden::unpack_k4(slot, signs, kh.data());
        eden::pack_v2(x.data(), slot, signs);
        eden::unpack_v2(slot, signs, vh.data());
        eden::eden_quant_dequant_3b(x.data(), signs, q3h.data());

        bool all_finite = true;
        for (size_t i = 0u; i < eden::kHeadDim; ++i) {
            all_finite = all_finite && std::isfinite(kh[i]) && std::isfinite(vh[i]) && std::isfinite(q3h[i]);
        }
        CHECK(all_finite, "all outputs finite across extreme norm scales");
        if (sc == 0.0f) {
            CHECK(slot.k_scale_eff == 0u && slot.v_scale_eff == 0u, "zero vector produces zero scale");
        }
    }

    // NaN / Inf sanitization
    std::array<float, eden::kHeadDim> bad{};
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    bad[1] = std::numeric_limits<float>::infinity();
    bad[2] = -std::numeric_limits<float>::infinity();
    bad[3] = 3.0f;

    eden::EdenK4V2Slot slot{};
    std::array<float, eden::kHeadDim> kh{};
    eden::pack_k4(bad.data(), slot, signs);
    eden::unpack_k4(slot, signs, kh.data());
    bool finite_bad = true;
    for (float v : kh) finite_bad = finite_bad && std::isfinite(v);
    CHECK(finite_bad, "NaN/Inf inputs sanitized to finite outputs");
    std::printf("[Test 5] Edge cases (0, 1e-8, 1e+4, NaN/Inf) verified\n");
}

// ----------------------------------------------------------------------------
// Test 6: Real Core-v6 CV6DUMP1 check (dsa_layer_0.cv6)
// Gracefully skipped if /tmp/cv6_dump_live/dsa_layer_0.cv6 is absent.
// ----------------------------------------------------------------------------
void test_real_corev6_dump() {
    const std::string path = "/tmp/cv6_dump_live/dsa_layer_0.cv6";
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        std::printf("[Test 6] SKIP: %s not present\n", path.c_str());
        return;
    }

    std::array<uint8_t, 128> hdr{};
    ifs.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    if (!ifs.good() || std::memcmp(hdr.data(), "CV6DUMP1", 8) != 0) {
        std::printf("[Test 6] SKIP: invalid CV6DUMP1 header\n");
        return;
    }

    auto read_u32 = [&](size_t off) {
        uint32_t v = 0u;
        std::memcpy(&v, hdr.data() + off, sizeof(v));
        return v;
    };
    const uint32_t num_heads    = read_u32(36);
    const uint32_t num_kv_heads = read_u32(40);
    const uint32_t head_dim     = read_u32(44);
    const uint32_t idx_heads    = read_u32(48);
    const uint32_t idx_dim      = read_u32(52);
    const uint32_t kv_dim       = num_kv_heads * head_dim;

    if (head_dim != eden::kHeadDim || num_kv_heads != 1u) {
        std::printf("[Test 6] SKIP: unexpected geometry head_dim=%u kv_heads=%u\n",
                    head_dim, num_kv_heads);
        return;
    }

    // Parse Record 1 (DSA Keys) and Record 2 (DSA Queries)
    uint32_t n_kv = 0u;
    uint32_t n_q = 0u;
    std::streamoff k_file_off = 0;
    std::streamoff v_file_off = 0;
    std::streamoff q_file_off = 0;

    std::streamoff pos = 128;
    while (ifs.good()) {
        ifs.seekg(pos, std::ios::beg);
        uint32_t tag = 0u;
        uint32_t count = 0u;
        uint64_t payload = 0u;
        ifs.read(reinterpret_cast<char*>(&tag), sizeof(tag));
        ifs.read(reinterpret_cast<char*>(&count), sizeof(count));
        ifs.read(reinterpret_cast<char*>(&payload), sizeof(payload));
        if (!ifs.good()) break;

        const std::streamoff data_off = pos + 16;
        if (tag == 0x00010001u) {
            n_kv = count;
            k_file_off = data_off
                       + static_cast<std::streamoff>(n_kv) * static_cast<std::streamoff>(sizeof(int32_t))
                       + static_cast<std::streamoff>(n_kv) * static_cast<std::streamoff>(idx_dim * sizeof(uint16_t));
            v_file_off = k_file_off
                       + static_cast<std::streamoff>(n_kv) * static_cast<std::streamoff>(kv_dim * sizeof(uint16_t));
        } else if (tag == 0x00010002u) {
            n_q = count;
            const size_t idx_q_dim = static_cast<size_t>(idx_heads) * idx_dim;
            const size_t idx_w_dim = static_cast<size_t>(idx_heads);
            q_file_off = data_off
                       + static_cast<std::streamoff>(n_q) * static_cast<std::streamoff>(sizeof(int32_t))
                       + static_cast<std::streamoff>(n_q) * static_cast<std::streamoff>(idx_q_dim * sizeof(uint16_t))
                       + static_cast<std::streamoff>(n_q) * static_cast<std::streamoff>(idx_w_dim * sizeof(float));
        }
        pos = data_off + static_cast<std::streamoff>(payload);
    }

    if (n_kv == 0u || n_q == 0u) {
        std::printf("[Test 6] SKIP: missing KV/Q records\n");
        return;
    }
    ifs.clear(); // clear eofbit set at end of record scan

    const size_t kv_slice = std::min<size_t>(n_kv, 2048u);
    const size_t q_slice  = std::min<size_t>(n_q, 64u);
    const size_t kv_stride = static_cast<size_t>(n_kv) / kv_slice;
    const size_t q_stride  = std::max<size_t>(1u, static_cast<size_t>(n_q) / q_slice);

    std::vector<float> K_ref(kv_slice * eden::kHeadDim);
    std::vector<float> V_ref(kv_slice * eden::kHeadDim);
    std::vector<float> Q_ref(q_slice * num_heads * eden::kHeadDim);

    std::vector<uint16_t> row_u16(num_heads * eden::kHeadDim);
    for (size_t i = 0u; i < kv_slice; ++i) {
        const size_t src = i * kv_stride;
        ifs.seekg(k_file_off + static_cast<std::streamoff>(src * kv_dim * sizeof(uint16_t)));
        ifs.read(reinterpret_cast<char*>(row_u16.data()),
                 static_cast<std::streamsize>(kv_dim * sizeof(uint16_t)));
        for (size_t d = 0u; d < eden::kHeadDim; ++d) {
            K_ref[i * eden::kHeadDim + d] = eden::fp16_to_fp32(row_u16[d]);
        }
        ifs.seekg(v_file_off + static_cast<std::streamoff>(src * kv_dim * sizeof(uint16_t)));
        ifs.read(reinterpret_cast<char*>(row_u16.data()),
                 static_cast<std::streamsize>(kv_dim * sizeof(uint16_t)));
        for (size_t d = 0u; d < eden::kHeadDim; ++d) {
            V_ref[i * eden::kHeadDim + d] = eden::fp16_to_fp32(row_u16[d]);
        }
    }

    const size_t q_row_elems = static_cast<size_t>(num_heads) * eden::kHeadDim;
    for (size_t i = 0u; i < q_slice; ++i) {
        const size_t src = i * q_stride;
        ifs.seekg(q_file_off + static_cast<std::streamoff>(src * q_row_elems * sizeof(uint16_t)));
        ifs.read(reinterpret_cast<char*>(row_u16.data()),
                 static_cast<std::streamsize>(q_row_elems * sizeof(uint16_t)));
        for (size_t d = 0u; d < q_row_elems; ++d) {
            Q_ref[i * q_row_elems + d] = eden::fp16_to_fp32(row_u16[d]);
        }
    }

    const auto signs_k = eden::make_rademacher_signs(0u, eden::kRoleKey);
    const auto signs_v = eden::make_rademacher_signs(0u, eden::kRoleValue);

    std::vector<float> K_unif(kv_slice * eden::kHeadDim);
    std::vector<float> V_unif(kv_slice * eden::kHeadDim);
    std::vector<float> K_eden(kv_slice * eden::kHeadDim);
    std::vector<float> V_eden(kv_slice * eden::kHeadDim);
    std::vector<float> V_eden_ctr(kv_slice * eden::kHeadDim);
    std::vector<float> K_3b(kv_slice * eden::kHeadDim);
    std::vector<float> V_3b(kv_slice * eden::kHeadDim);

    // Chunk-mean for V (512-tok chunks => +1 B/tok)
    constexpr size_t kChunkTok = 512u;
    std::array<uint16_t, eden::kHeadDim> v_mean_fp16{};

    for (size_t i = 0u; i < kv_slice; ++i) {
        const float* kr = K_ref.data() + i * eden::kHeadDim;
        const float* vr = V_ref.data() + i * eden::kHeadDim;

        uniform_wht_quant_dequant(kr, signs_k, 4, K_unif.data() + i * eden::kHeadDim);
        uniform_wht_quant_dequant(vr, signs_v, 2, V_unif.data() + i * eden::kHeadDim);

        eden::EdenK4V2Slot slot{};
        eden::pack_k4(kr, slot, signs_k);
        eden::unpack_k4(slot, signs_k, K_eden.data() + i * eden::kHeadDim);
        eden::pack_v2(vr, slot, signs_v);
        eden::unpack_v2(slot, signs_v, V_eden.data() + i * eden::kHeadDim);

        eden::eden_quant_dequant_3b(kr, signs_k, K_3b.data() + i * eden::kHeadDim);
        eden::eden_quant_dequant_3b(vr, signs_v, V_3b.data() + i * eden::kHeadDim);
    }

    for (size_t base = 0u; base < kv_slice; base += kChunkTok) {
        const size_t n = std::min(kChunkTok, kv_slice - base);
        eden::compute_v_chunk_mean_fp16(V_ref.data() + base * eden::kHeadDim, n, v_mean_fp16.data());
        for (size_t j = 0u; j < n; ++j) {
            const size_t idx = base + j;
            std::array<uint8_t, eden::kV2PackedBytes> packed{};
            uint16_t scale = 0u;
            eden::pack_v2_chunk_centered(V_ref.data() + idx * eden::kHeadDim,
                                         v_mean_fp16.data(), packed.data(), &scale, signs_v);
            eden::unpack_v2_chunk_centered(packed.data(), scale, v_mean_fp16.data(),
                                           signs_v, V_eden_ctr.data() + idx * eden::kHeadDim);
        }
    }

    auto eval_attn = [&](const std::vector<float>& Kq, const std::vector<float>& Vq) {
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(eden::kHeadDim));
        std::vector<double> s_ref(kv_slice), s_q(kv_slice), p_ref(kv_slice), p_q(kv_slice);
        std::array<double, eden::kHeadDim> o_ref{}, o_q{};

        double sum_kl = 0.0;
        double sum_l2 = 0.0;
        size_t n_eval = 0u;

        for (size_t qi = 0u; qi < q_slice; ++qi) {
            for (uint32_t h = 0u; h < num_heads; ++h) {
                const float* q = Q_ref.data() + (qi * num_heads + h) * eden::kHeadDim;
                double mr = -1e300, mq = -1e300;
                for (size_t ki = 0u; ki < kv_slice; ++ki) {
                    const double sr = static_cast<double>(dot256(q, K_ref.data() + ki * eden::kHeadDim)) * attn_scale;
                    const double sq = static_cast<double>(dot256(q, Kq.data() + ki * eden::kHeadDim)) * attn_scale;
                    s_ref[ki] = sr;
                    s_q[ki] = sq;
                    if (sr > mr) mr = sr;
                    if (sq > mq) mq = sq;
                }
                double zr = 0.0, zq = 0.0;
                for (size_t ki = 0u; ki < kv_slice; ++ki) {
                    p_ref[ki] = std::exp(s_ref[ki] - mr);
                    p_q[ki]   = std::exp(s_q[ki] - mq);
                    zr += p_ref[ki];
                    zq += p_q[ki];
                }
                double kl = 0.0;
                o_ref.fill(0.0);
                o_q.fill(0.0);
                for (size_t ki = 0u; ki < kv_slice; ++ki) {
                    const double pr = p_ref[ki] / zr;
                    const double pq = p_q[ki] / zq;
                    if (pr > 1.0e-12) {
                        kl += pr * std::log(pr / std::max(pq, 1.0e-12));
                    }
                    const float* vr = V_ref.data() + ki * eden::kHeadDim;
                    const float* vq = Vq.data() + ki * eden::kHeadDim;
                    for (size_t d = 0u; d < eden::kHeadDim; ++d) {
                        o_ref[d] += pr * static_cast<double>(vr[d]);
                        o_q[d]   += pq * static_cast<double>(vq[d]);
                    }
                }
                double diff2 = 0.0, ref2 = 0.0;
                for (size_t d = 0u; d < eden::kHeadDim; ++d) {
                    const double diff = o_q[d] - o_ref[d];
                    diff2 += diff * diff;
                    ref2 += o_ref[d] * o_ref[d];
                }
                sum_kl += kl;
                sum_l2 += std::sqrt(diff2) / std::sqrt(std::max(ref2, 1.0e-12));
                ++n_eval;
            }
        }
        return std::pair<double, double>{sum_kl / static_cast<double>(n_eval),
                                         sum_l2 / static_cast<double>(n_eval)};
    };

    const auto [kl_unif, l2_unif] = eval_attn(K_unif, V_unif);
    const auto [kl_eden, l2_eden] = eval_attn(K_eden, V_eden);
    const auto [kl_ctr,  l2_ctr]  = eval_attn(K_eden, V_eden_ctr);
    const auto [kl_3b,   l2_3b]   = eval_attn(K_3b, V_3b);

    std::printf("[Test 6] Real Core-v6 dsa_layer_0.cv6 (%zu K/V x %zu Q x %u H):\n",
                kv_slice, q_slice, num_heads);
    std::printf("  Uniform WHT K4V2       : KL=%.6f  Out-L2=%.6f\n", kl_unif, l2_unif);
    std::printf("  EDEN K4V2 (drop-in)    : KL=%.6f  Out-L2=%.6f  (KL %+.1f%%, L2 %+.1f%%)\n",
                kl_eden, l2_eden,
                100.0 * (kl_eden - kl_unif) / kl_unif,
                100.0 * (l2_eden - l2_unif) / l2_unif);
    std::printf("  EDEN K4V2 + 512B V-mean: KL=%.6f  Out-L2=%.6f  (KL %+.1f%%, L2 %+.1f%%)\n",
                kl_ctr, l2_ctr,
                100.0 * (kl_ctr - kl_unif) / kl_unif,
                100.0 * (l2_ctr - l2_unif) / l2_unif);
    std::printf("  EDEN K3V3 (192 B/tok)  : KL=%.6f  Out-L2=%.6f  (KL %+.1f%%, L2 %+.1f%%)\n",
                kl_3b, l2_3b,
                100.0 * (kl_3b - kl_unif) / kl_unif,
                100.0 * (l2_3b - l2_unif) / l2_unif);

    CHECK(kl_eden < kl_unif, "EDEN K4V2 strictly beats uniform WHT K4V2 on Attention KL");
    CHECK(l2_eden < l2_unif, "EDEN K4V2 strictly beats uniform WHT K4V2 on Output-L2");
    CHECK(l2_ctr < l2_eden, "512B chunk-mean V further lowers Output-L2");
}

} // namespace

int main() {
    test_fwht_involution_and_parseval();
    test_unbiasedness_monte_carlo();
    test_dot_q_packed_k4_equivalence();
    test_pack_unpack_roundtrip();
    test_edge_cases();
    test_real_corev6_dump();

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
