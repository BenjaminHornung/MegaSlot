// ============================================================================
// Wave-7E #2: Standalone RX 7900 XTX (gfx1100) GPU Parity Test
// ============================================================================
// Verifies all three Core-v7 RDNA3 kernels in nemochonk_v7_rdna3_kernels.cu
// via their typed host launchers in nemochonk_v7_rdna3_kernels.cuh:
//
//   (a) launch_k1s_int8_sudot4
//         - M in {1, 4}, R = 160 (5 x 32-element rank groups), N_out = 256
//         - alpha_0 in {0.0, 0.5, 1.0, 1.15}
//         - 100x OP-Diag / svh invariance (leak < 1e-6)
//         - Optional Dual-INT8 residual on top-32 modes (use_dual_hi = 0 / 1)
//         - vs CPU FP64 reference: rel_l2 < 1e-5
//
//   (b) launch_k1s_int8_wmma_iu8
//         - M = 16, R = 160, N_out = 256
//         - alpha_0 in {0.0, 1.0, 1.15}
//         - vs CPU FP64 reference: rel_l2 < 1e-5
//         - vs launch_k1s_int8_sudot4 (4 x M=4): rel_l2 < 1e-6 (reports ULPs)
//         - Also validates svh_f16 = nullptr path
//
//   (c) launch_lm_head_tiered_654_1dispatch
//         - Full 1,152 WGs x 128 rows = 147,456 vocab (1 dispatch)
//         - Gemini20_60_20 tiering: g6_end_wg = 230, g5_end_wg = 922
//         - Non-identity bijective inv_perm scatter (all 147,456 IDs verified)
//         - Exact EXL3 mul1 codebook decode across 6b / 5b / 4b tiers
//         - vs CPU FP64 reference on boundary WGs of all 3 tiers: rel_l2 < 1e-5
//
//   (d) launch_fused_dlc_gemv_lora_w32
//         - M=128, K=768, pad=+128B (pad_f4=8), r=32
//         - Odd M=127 tail guard (pad=+128B, r=32)
//         - r=0 pure GEMV (lora_z=nullptr, lora_B=nullptr)
//         - Poisoned +128B padding gap to verify coprime stride never leaks
//         - vs CPU FP64 reference: max_rel < 1e-5
//
// Labelled "gpu" in CMake so CPU-safe `ctest -LE gpu` excludes it.
// ============================================================================

#include "nemochonk_v7_rdna3_kernels.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && !defined(__HIP__)

int main() {
    std::printf("test_v7_rdna3_gpu_parity: SKIP (HIP-only test)\n");
    return 0;
}

#else

#include <hip/hip_runtime.h>

namespace {

using namespace hf::nemochonk::v7_rdna3;

// Self-contained IEEE-754 F16 / packing / WHT-128 host helpers
// (avoids pulling nemochonk_lora_int8.hpp's recursive JsonValue through hipcc).
namespace li8 {

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        exp = 1u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            --exp;
        }
        mant &= 0x03FFu;
        return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t rounded = (mant + half_lsb - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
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

inline int32_t pack_i8x4_le(int8_t a, int8_t b, int8_t c, int8_t d) noexcept {
    const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(a)) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
    return static_cast<int32_t>(u);
}

inline void wht128_inplace(float v[128]) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) {
        v[i] *= kWht128InvSqrt;
    }
}

}  // namespace li8

int g_pass = 0;
int g_fail = 0;

void check_cond(bool cond, const char* msg, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL line %d] %s\n", line, msg);
    }
}

#define CHECK(expr) check_cond((expr), #expr, __LINE__)

void hip_check(hipError_t err, const char* what, int line) {
    if (err != hipSuccess) {
        ++g_fail;
        std::fprintf(stderr, "[HIP ERR line %d] %s: %d (%s)\n",
                     line, what, static_cast<int>(err), hipGetErrorString(err));
        std::exit(1);
    }
}

#define HIP_CHECK(expr) hip_check((expr), #expr, __LINE__)

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) {
            HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }
    DevBuf& operator=(DevBuf&& other) noexcept {
        if (this != &other) {
            if (ptr) (void)hipFree(ptr);
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }

    void copy_from(const std::vector<T>& host) {
        if (host.empty()) return;
        HIP_CHECK(hipMemcpy(ptr, host.data(), host.size() * sizeof(T),
                            hipMemcpyHostToDevice));
    }

    void copy_from_ptr(const T* host, size_t n) {
        if (n == 0) return;
        HIP_CHECK(hipMemcpy(ptr, host, n * sizeof(T), hipMemcpyHostToDevice));
    }

    std::vector<T> copy_to_host() const {
        std::vector<T> out(count);
        if (count > 0) {
            HIP_CHECK(hipMemcpy(out.data(), ptr, count * sizeof(T),
                                hipMemcpyDeviceToHost));
        }
        return out;
    }
};

struct ErrorMetrics {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    size_t ulp_diffs = 0;
};

template <typename RefT>
ErrorMetrics compute_metrics(const std::vector<float>& got,
                             const std::vector<RefT>& ref) {
    ErrorMetrics m{};
    const size_t n = std::min(got.size(), ref.size());
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double d = std::fabs(g - r);
        if (d > m.max_abs) m.max_abs = d;
        diff_sq += d * d;
        ref_sq += r * r;
        const uint32_t ug = std::bit_cast<uint32_t>(got[i]);
        const uint32_t ur = std::bit_cast<uint32_t>(static_cast<float>(ref[i]));
        if (ug != ur) ++m.ulp_diffs;
    }
    const double denom = std::max(std::sqrt(ref_sq), 1e-6);
    m.rel_l2 = std::sqrt(diff_sq) / denom;
    return m;
}

// ----------------------------------------------------------------------------
// Portable FP64 Reference Helpers
// ----------------------------------------------------------------------------
void wht128_fp64_inplace(double v[128]) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv_sqrt = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) {
        v[i] *= inv_sqrt;
    }
}

int32_t dot_i8x4_exact(int32_t a, int32_t b) noexcept {
    int32_t sum = 0;
    for (int i = 0; i < 4; ++i) {
        const int32_t ba = static_cast<int8_t>((static_cast<uint32_t>(a) >> (i * 8)) & 0xFFu);
        const int32_t bb = static_cast<int8_t>((static_cast<uint32_t>(b) >> (i * 8)) & 0xFFu);
        sum += ba * bb;
    }
    return sum;
}

uint32_t cpu_sad_u8(uint32_t a, uint32_t b, uint32_t acc) noexcept {
    uint32_t sum = acc;
    for (int i = 0; i < 4; ++i) {
        const int ba = static_cast<int>((a >> (i * 8)) & 0xFFu);
        const int bb = static_cast<int>((b >> (i * 8)) & 0xFFu);
        sum += static_cast<uint32_t>(std::abs(ba - bb));
    }
    return sum;
}

uint16_t cpu_hfma_bits(uint16_t a_bits, uint16_t b_bits, uint16_t c_bits) noexcept {
    const double a = static_cast<double>(li8::f16_bits_to_f32(a_bits));
    const double b = static_cast<double>(li8::f16_bits_to_f32(b_bits));
    const double c = static_cast<double>(li8::f16_bits_to_f32(c_bits));
    return li8::f32_to_f16_bits(static_cast<float>(std::fma(a, b, c)));
}

double decode_mul1_fp64(uint32_t state16) noexcept {
    const uint32_t x = (state16 & 0xFFFFu) * kExl3Mul1Const;
    const uint32_t sum = cpu_sad_u8(x, 0u, kExl3Mul1Acc);
    const uint16_t out_h = cpu_hfma_bits(
        static_cast<uint16_t>(sum), kExl3Mul1KInvF16Bits, kExl3Mul1KBiasF16Bits);
    return static_cast<double>(li8::f16_bits_to_f32(out_h));
}

uint32_t naive_read_ring_state16(const uint32_t* ring, uint32_t bpw, uint32_t idx) noexcept {
    const uint32_t ring_bits = 256u * bpw;
    const uint32_t bit0 = idx * bpw;
    uint32_t state = 0u;
    for (uint32_t b = 0u; b < 16u; ++b) {
        const uint32_t pos = (bit0 + b) % ring_bits;
        const uint32_t bit = (ring[pos >> 5] >> (pos & 31u)) & 1u;
        state |= (bit << b);
    }
    return state;
}

double cpu_lm_head_row_fp64(const uint16_t* h_in_f16,
                            const uint32_t* row_rings,
                            uint32_t bpw,
                            float row_sc) noexcept {
    const uint32_t words_per_ring = (kLmHeadWeightsPerRing * bpw) / 32u;
    double acc = 0.0;
    for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
        const uint32_t* ring = row_rings + static_cast<size_t>(r) * words_per_ring;
        for (uint32_t i = 0u; i < kLmHeadWeightsPerRing; ++i) {
            const uint32_t st = naive_read_ring_state16(ring, bpw, i);
            const double w = decode_mul1_fp64(st);
            const double h = static_cast<double>(
                li8::f16_bits_to_f32(h_in_f16[r * kLmHeadWeightsPerRing + i]));
            acc += w * h;
        }
    }
    return acc * static_cast<double>(row_sc);
}

// ----------------------------------------------------------------------------
// Deterministic K1s_int8 Fixture (R = 160 = 5 x 32-element groups)
// ----------------------------------------------------------------------------
struct K1sFixture {
    uint32_t M = 16u;
    uint32_t N_out = 256u;
    std::vector<float> acc_base_in;
    std::vector<float> acc_base_post_wht;
    std::vector<uint16_t> svh_f16;
    std::vector<uint16_t> svh_100x_f16;
    std::vector<int32_t> s_q8;
    std::vector<float> s_scales;
    std::vector<int32_t> B_q8;
    std::vector<uint16_t> B_scales_f16;
    std::vector<int32_t> B_lo_q8;
    std::vector<uint16_t> B_lo_sc_f16;
};

K1sFixture make_k1s_fixture(uint32_t M, uint32_t N_out, uint32_t seed) {
    K1sFixture fx;
    fx.M = M;
    fx.N_out = N_out;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> q8_dist(-127, 127);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sc_dist(0.004f, 0.04f);

    fx.acc_base_in.resize(static_cast<size_t>(M) * N_out);
    fx.acc_base_post_wht.resize(static_cast<size_t>(M) * N_out);
    for (float& v : fx.acc_base_in) v = f_dist(rng);

    for (uint32_t m = 0u; m < M; ++m) {
        const size_t m_off = static_cast<size_t>(m) * N_out;
        for (uint32_t nb = 0u; nb < N_out; nb += 128u) {
            std::array<float, 128> blk{};
            for (uint32_t i = 0u; i < 128u; ++i) {
                blk[i] = fx.acc_base_in[m_off + nb + i];
            }
            li8::wht128_inplace(blk.data());
            for (uint32_t i = 0u; i < 128u; ++i) {
                fx.acc_base_post_wht[m_off + nb + i] = blk[i];
            }
        }
    }

    fx.svh_f16.resize(N_out);
    fx.svh_100x_f16.resize(N_out);
    for (uint32_t n = 0u; n < N_out; ++n) {
        const float sv = 0.25f + 0.75f * std::fabs(f_dist(rng));
        fx.svh_f16[n] = li8::f32_to_f16_bits(sv);
        fx.svh_100x_f16[n] = li8::f32_to_f16_bits(sv * 100.0f);
    }

    fx.s_q8.resize(static_cast<size_t>(M) * kK1sPackedI32PerRow);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t w = 0u; w < kK1sPackedI32PerRow; ++w) {
            fx.s_q8[static_cast<size_t>(m) * kK1sPackedI32PerRow + w] =
                li8::pack_i8x4_le(static_cast<int8_t>(q8_dist(rng)),
                                  static_cast<int8_t>(q8_dist(rng)),
                                  static_cast<int8_t>(q8_dist(rng)),
                                  static_cast<int8_t>(q8_dist(rng)));
        }
    }

    fx.s_scales.resize(static_cast<size_t>(M) * kK1sNumGroups);
    for (float& v : fx.s_scales) v = sc_dist(rng);

    fx.B_q8.resize(static_cast<size_t>(N_out) * kK1sPackedI32PerRow);
    fx.B_scales_f16.resize(static_cast<size_t>(N_out) * kK1sNumGroups);
    fx.B_lo_q8.resize(static_cast<size_t>(N_out) * kK1sPackedI32PerGroup);
    fx.B_lo_sc_f16.resize(N_out);

    for (uint32_t n = 0u; n < N_out; ++n) {
        for (uint32_t w = 0u; w < kK1sPackedI32PerRow; ++w) {
            fx.B_q8[static_cast<size_t>(n) * kK1sPackedI32PerRow + w] =
                li8::pack_i8x4_le(static_cast<int8_t>(q8_dist(rng)),
                                  static_cast<int8_t>(q8_dist(rng)),
                                  static_cast<int8_t>(q8_dist(rng)),
                                  static_cast<int8_t>(q8_dist(rng)));
        }
        for (uint32_t g = 0u; g < kK1sNumGroups; ++g) {
            fx.B_scales_f16[static_cast<size_t>(n) * kK1sNumGroups + g] =
                li8::f32_to_f16_bits(sc_dist(rng));
        }
        for (uint32_t w = 0u; w < kK1sPackedI32PerGroup; ++w) {
            fx.B_lo_q8[static_cast<size_t>(n) * kK1sPackedI32PerGroup + w] =
                li8::pack_i8x4_le(static_cast<int8_t>(q8_dist(rng)),
                                  static_cast<int8_t>(q8_dist(rng)),
                                  static_cast<int8_t>(q8_dist(rng)),
                                  static_cast<int8_t>(q8_dist(rng)));
        }
        fx.B_lo_sc_f16[n] = li8::f32_to_f16_bits(sc_dist(rng) * 0.05f);
    }
    return fx;
}

std::vector<double> cpu_k1s_fp64_ref(const K1sFixture& fx,
                                     const float* acc_base_in,
                                     const uint16_t* svh_f16,
                                     uint32_t M,
                                     float alpha_0,
                                     bool use_dual_hi) {
    std::vector<double> out(static_cast<size_t>(M) * fx.N_out, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        const size_t m_off = static_cast<size_t>(m) * fx.N_out;
        const int32_t* s_row = fx.s_q8.data() + static_cast<size_t>(m) * kK1sPackedI32PerRow;
        const float* sc_row = fx.s_scales.data() + static_cast<size_t>(m) * kK1sNumGroups;
        std::array<double, kK1sNumGroups> sg{};
        for (uint32_t g = 0u; g < kK1sNumGroups; ++g) {
            const double gain = (g < kK1sSlot0Groups) ? static_cast<double>(alpha_0) : 1.0;
            sg[g] = static_cast<double>(sc_row[g]) * gain;
        }

        for (uint32_t nb = 0u; nb < fx.N_out; nb += 128u) {
            double base_blk[128];
            for (uint32_t i = 0u; i < 128u; ++i) {
                base_blk[i] = static_cast<double>(acc_base_in[m_off + nb + i]);
            }
            wht128_fp64_inplace(base_blk);

            for (uint32_t i = 0u; i < 128u; ++i) {
                const uint32_t col = nb + i;
                const int32_t* brow =
                    fx.B_q8.data() + static_cast<size_t>(col) * kK1sPackedI32PerRow;
                const uint16_t* bsc =
                    fx.B_scales_f16.data() + static_cast<size_t>(col) * kK1sNumGroups;
                double lora = 0.0;
                for (uint32_t g = 0u; g < kK1sNumGroups; ++g) {
                    int32_t idot = 0;
                    for (uint32_t w = 0u; w < kK1sPackedI32PerGroup; ++w) {
                        idot += dot_i8x4_exact(brow[g * kK1sPackedI32PerGroup + w],
                                               s_row[g * kK1sPackedI32PerGroup + w]);
                    }
                    const double bs = static_cast<double>(li8::f16_bits_to_f32(bsc[g]));
                    lora += static_cast<double>(idot) * bs * sg[g];
                }
                if (use_dual_hi) {
                    int32_t idot_lo = 0;
                    const int32_t* blr =
                        fx.B_lo_q8.data() + static_cast<size_t>(col) * kK1sPackedI32PerGroup;
                    for (uint32_t w = 0u; w < kK1sPackedI32PerGroup; ++w) {
                        idot_lo += dot_i8x4_exact(blr[w], s_row[w]);
                    }
                    const double los =
                        static_cast<double>(li8::f16_bits_to_f32(fx.B_lo_sc_f16[col]));
                    lora += static_cast<double>(idot_lo) * los * sg[0];
                }
                const double sv = svh_f16 ? static_cast<double>(li8::f16_bits_to_f32(svh_f16[col]))
                                          : 1.0;
                out[m_off + col] = std::fma(base_blk[i], sv, lora);
            }
        }
    }
    return out;
}

// ----------------------------------------------------------------------------
// (a) launch_k1s_int8_sudot4 GPU Parity + 100x OP-Diag/svh Leak Check
// ----------------------------------------------------------------------------
void test_k1s_sudot4_gpu_parity() {
    std::printf("\n=== (a) launch_k1s_int8_sudot4 (M=1,4, R=160, dual_hi=0/1, 100x OP-Diag) ===\n");
    const K1sFixture fx = make_k1s_fixture(4u, 256u, 20260712u);
    const std::vector<float> zero_base(fx.acc_base_in.size(), 0.0f);

    DevBuf<float> d_base(fx.acc_base_in.size());
    DevBuf<float> d_zero(zero_base.size());
    DevBuf<uint16_t> d_svh(fx.svh_f16.size());
    DevBuf<uint16_t> d_svh_100x(fx.svh_100x_f16.size());
    DevBuf<int32_t> d_s_q8(fx.s_q8.size());
    DevBuf<float> d_s_sc(fx.s_scales.size());
    DevBuf<int32_t> d_B_q8(fx.B_q8.size());
    DevBuf<uint16_t> d_B_sc(fx.B_scales_f16.size());
    DevBuf<int32_t> d_B_lo_q8(fx.B_lo_q8.size());
    DevBuf<uint16_t> d_B_lo_sc(fx.B_lo_sc_f16.size());
    DevBuf<float> d_y(static_cast<size_t>(fx.M) * fx.N_out);

    d_base.copy_from(fx.acc_base_in);
    d_zero.copy_from(zero_base);
    d_svh.copy_from(fx.svh_f16);
    d_svh_100x.copy_from(fx.svh_100x_f16);
    d_s_q8.copy_from(fx.s_q8);
    d_s_sc.copy_from(fx.s_scales);
    d_B_q8.copy_from(fx.B_q8);
    d_B_sc.copy_from(fx.B_scales_f16);
    d_B_lo_q8.copy_from(fx.B_lo_q8);
    d_B_lo_sc.copy_from(fx.B_lo_sc_f16);

    const std::array<float, 4> alphas = {0.0f, 0.5f, 1.0f, 1.15f};
    for (uint32_t M : {1u, 4u}) {
        for (uint32_t dual_hi : {0u, 1u}) {
            for (float alpha_0 : alphas) {
                K1sSudot4Params p{};
                p.acc_base_in = d_base.ptr;
                p.svh_f16 = d_svh_100x.ptr; // Include 100x OP-Diag/svh scaling
                p.s_q8 = d_s_q8.ptr;
                p.s_scales = d_s_sc.ptr;
                p.B_q8 = d_B_q8.ptr;
                p.B_scales_f16 = d_B_sc.ptr;
                p.B_lo_q8 = dual_hi ? d_B_lo_q8.ptr : nullptr;
                p.B_lo_sc_f16 = dual_hi ? d_B_lo_sc.ptr : nullptr;
                p.y_out = d_y.ptr;
                p.N_out = fx.N_out;
                p.M = M;
                p.alpha_0 = alpha_0;
                p.use_dual_hi = dual_hi;

                CHECK(launch_k1s_int8_sudot4(p, nullptr));
                HIP_CHECK(hipDeviceSynchronize());

                const size_t n_elem = static_cast<size_t>(M) * fx.N_out;
                std::vector<float> got = d_y.copy_to_host();
                got.resize(n_elem);
                const std::vector<double> ref = cpu_k1s_fp64_ref(
                    fx, fx.acc_base_in.data(), fx.svh_100x_f16.data(), M, alpha_0, dual_hi != 0u);
                const ErrorMetrics em = compute_metrics(got, ref);
                std::printf("  sudot4 M=%u dual=%u alpha=%.2f: rel_l2=%.3e max_abs=%.3e ulp_diffs=%zu\n",
                            M, dual_hi, alpha_0, em.rel_l2, em.max_abs, em.ulp_diffs);
                CHECK(em.rel_l2 < 1e-5);
            }
        }

        // Direct 100x OP-Diag/svh leak test: acc_base=0 => svh scaling must NOT leak into LoRA
        K1sSudot4Params p1{};
        p1.acc_base_in = d_zero.ptr;
        p1.svh_f16 = d_svh.ptr;
        p1.s_q8 = d_s_q8.ptr;
        p1.s_scales = d_s_sc.ptr;
        p1.B_q8 = d_B_q8.ptr;
        p1.B_scales_f16 = d_B_sc.ptr;
        p1.B_lo_q8 = d_B_lo_q8.ptr;
        p1.B_lo_sc_f16 = d_B_lo_sc.ptr;
        p1.y_out = d_y.ptr;
        p1.N_out = fx.N_out;
        p1.M = M;
        p1.alpha_0 = 1.0f;
        p1.use_dual_hi = 1u;

        CHECK(launch_k1s_int8_sudot4(p1, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> y_1x = d_y.copy_to_host();
        y_1x.resize(static_cast<size_t>(M) * fx.N_out);

        K1sSudot4Params p100 = p1;
        p100.svh_f16 = d_svh_100x.ptr;
        CHECK(launch_k1s_int8_sudot4(p100, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> y_100x = d_y.copy_to_host();
        y_100x.resize(static_cast<size_t>(M) * fx.N_out);

        const ErrorMetrics leak = compute_metrics(y_100x, y_1x);
        std::printf("  OP-Diag 100x leak M=%u: rel_l2=%.3e max_abs=%.3e ulp_diffs=%zu\n",
                    M, leak.rel_l2, leak.max_abs, leak.ulp_diffs);
        CHECK(leak.rel_l2 < 1e-6 && leak.max_abs < 1e-6);
    }
}

// ----------------------------------------------------------------------------
// (b) launch_k1s_int8_wmma_iu8 GPU Parity vs FP64 & sudot4
// ----------------------------------------------------------------------------
void test_k1s_wmma_iu8_gpu_parity() {
    std::printf("\n=== (b) launch_k1s_int8_wmma_iu8 (M=16, R=160 vs FP64 & sudot4) ===\n");
    constexpr uint32_t M = 16u;
    constexpr uint32_t N_out = 256u;
    const K1sFixture fx = make_k1s_fixture(M, N_out, 20260713u);

    DevBuf<float> d_base_in(fx.acc_base_in.size());
    DevBuf<float> d_base_post(fx.acc_base_post_wht.size());
    DevBuf<uint16_t> d_svh(fx.svh_f16.size());
    DevBuf<int32_t> d_s_q8(fx.s_q8.size());
    DevBuf<float> d_s_sc(fx.s_scales.size());
    DevBuf<int32_t> d_B_q8(fx.B_q8.size());
    DevBuf<uint16_t> d_B_sc(fx.B_scales_f16.size());
    DevBuf<float> d_y_wmma(static_cast<size_t>(M) * N_out);
    DevBuf<float> d_y_sudot4(static_cast<size_t>(M) * N_out);

    d_base_in.copy_from(fx.acc_base_in);
    d_base_post.copy_from(fx.acc_base_post_wht);
    d_svh.copy_from(fx.svh_f16);
    d_s_q8.copy_from(fx.s_q8);
    d_s_sc.copy_from(fx.s_scales);
    d_B_q8.copy_from(fx.B_q8);
    d_B_sc.copy_from(fx.B_scales_f16);

    const std::array<float, 3> alphas = {0.0f, 1.0f, 1.15f};
    for (float alpha_0 : alphas) {
        // 1. WMMA M=16 with svh_f16
        K1sWmmaIu8Params wp{};
        wp.acc_base_mat = d_base_post.ptr;
        wp.svh_f16 = d_svh.ptr;
        wp.s_q8 = d_s_q8.ptr;
        wp.s_scales = d_s_sc.ptr;
        wp.B_q8 = d_B_q8.ptr;
        wp.B_scales_f16 = d_B_sc.ptr;
        wp.y_out = d_y_wmma.ptr;
        wp.N_out = N_out;
        wp.M = M;
        wp.alpha_0 = alpha_0;

        CHECK(launch_k1s_int8_wmma_iu8(wp, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        const std::vector<float> y_wmma = d_y_wmma.copy_to_host();

        // 2. Stitch 4 x M=4 sudot4 launches
        for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
            K1sSudot4Params sp{};
            sp.acc_base_in = d_base_in.ptr + static_cast<size_t>(m0) * N_out;
            sp.svh_f16 = d_svh.ptr;
            sp.s_q8 = d_s_q8.ptr + static_cast<size_t>(m0) * kK1sPackedI32PerRow;
            sp.s_scales = d_s_sc.ptr + static_cast<size_t>(m0) * kK1sNumGroups;
            sp.B_q8 = d_B_q8.ptr;
            sp.B_scales_f16 = d_B_sc.ptr;
            sp.y_out = d_y_sudot4.ptr + static_cast<size_t>(m0) * N_out;
            sp.N_out = N_out;
            sp.M = 4u;
            sp.alpha_0 = alpha_0;
            sp.use_dual_hi = 0u;
            CHECK(launch_k1s_int8_sudot4(sp, nullptr));
        }
        HIP_CHECK(hipDeviceSynchronize());
        const std::vector<float> y_sudot4 = d_y_sudot4.copy_to_host();

        // 3. Compare WMMA vs CPU FP64 and vs sudot4
        const std::vector<double> ref = cpu_k1s_fp64_ref(
            fx, fx.acc_base_in.data(), fx.svh_f16.data(), M, alpha_0, false);
        const ErrorMetrics em_fp64 = compute_metrics(y_wmma, ref);
        const ErrorMetrics em_s4 = compute_metrics(y_wmma, y_sudot4);
        std::printf("  wmma M=16 alpha=%.2f: vs_fp64 rel_l2=%.3e | vs_sudot4 rel_l2=%.3e ulp_diffs=%zu\n",
                    alpha_0, em_fp64.rel_l2, em_s4.rel_l2, em_s4.ulp_diffs);
        CHECK(em_fp64.rel_l2 < 1e-5);
        CHECK(em_s4.rel_l2 < 1e-6);

        // 4. Also verify WMMA with svh_f16 = nullptr
        wp.svh_f16 = nullptr;
        CHECK(launch_k1s_int8_wmma_iu8(wp, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        const std::vector<float> y_wmma_nosvh = d_y_wmma.copy_to_host();
        const std::vector<double> ref_nosvh = cpu_k1s_fp64_ref(
            fx, fx.acc_base_in.data(), nullptr, M, alpha_0, false);
        const ErrorMetrics em_nosvh = compute_metrics(y_wmma_nosvh, ref_nosvh);
        std::printf("  wmma M=16 alpha=%.2f (svh=null): vs_fp64 rel_l2=%.3e\n",
                    alpha_0, em_nosvh.rel_l2);
        CHECK(em_nosvh.rel_l2 < 1e-5);
    }
}

// ----------------------------------------------------------------------------
// (c) launch_lm_head_tiered_654_1dispatch GPU Parity (6/5/4 bpw + inv_perm)
// ----------------------------------------------------------------------------
void fill_xorshift32(std::vector<uint32_t>& buf, uint32_t seed) {
    uint32_t x = seed ? seed : 1u;
    for (uint32_t& v : buf) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        v = x;
    }
}

void test_lm_head_tiered_654_gpu_parity() {
    std::printf("\n=== (c) launch_lm_head_tiered_654_1dispatch (1,152 WGs x 128 = 147,456 vocab) ===\n");
    constexpr uint32_t g6_end_wg = 230u; // Gemini20_60_20: 230 Tier-6, 692 Tier-5, 230 Tier-4
    constexpr uint32_t g5_end_wg = 922u;
    constexpr uint32_t w6_wgs = g6_end_wg;
    constexpr uint32_t w5_wgs = g5_end_wg - g6_end_wg;
    constexpr uint32_t w4_wgs = kLmHeadTotalWgs - g5_end_wg;

    std::mt19937 rng(20260714u);
    std::uniform_real_distribution<float> f_dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> sc_dist(0.25f, 1.5f);

    std::vector<uint16_t> h_in_f16(kLmHeadHiddenDim);
    for (uint16_t& h : h_in_f16) h = li8::f32_to_f16_bits(f_dist(rng));

    std::vector<float> row_sc(kLmHeadVocabSize);
    for (float& s : row_sc) s = sc_dist(rng);

    std::vector<uint32_t> inv_perm(kLmHeadVocabSize);
    std::iota(inv_perm.begin(), inv_perm.end(), 0u);
    std::shuffle(inv_perm.begin(), inv_perm.end(), rng);

    const size_t w6_words = static_cast<size_t>(w6_wgs) * kLmHeadRowsPerWg *
                            kLmHeadRingsPerRow * kTier6WordsPerRing;
    const size_t w5_words = static_cast<size_t>(w5_wgs) * kLmHeadRowsPerWg *
                            kLmHeadRingsPerRow * kTier5WordsPerRing;
    const size_t w4_words = static_cast<size_t>(w4_wgs) * kLmHeadRowsPerWg *
                            kLmHeadRingsPerRow * kTier4WordsPerRing;

    std::vector<uint32_t> w6_buf(w6_words);
    std::vector<uint32_t> w5_buf(w5_words);
    std::vector<uint32_t> w4_buf(w4_words);
    fill_xorshift32(w6_buf, 0x6B006B01u);
    fill_xorshift32(w5_buf, 0x5B005B02u);
    fill_xorshift32(w4_buf, 0x4B004B03u);

    constexpr float kSentinel = -999999.0f;
    std::vector<float> init_logits(kLmHeadVocabSize, kSentinel);

    DevBuf<uint16_t> d_h_in(h_in_f16.size());
    DevBuf<uint32_t> d_w6(w6_buf.size());
    DevBuf<uint32_t> d_w5(w5_buf.size());
    DevBuf<uint32_t> d_w4(w4_buf.size());
    DevBuf<float> d_row_sc(row_sc.size());
    DevBuf<uint32_t> d_inv_perm(inv_perm.size());
    DevBuf<float> d_logits(init_logits.size());

    d_h_in.copy_from(h_in_f16);
    d_w6.copy_from(w6_buf);
    d_w5.copy_from(w5_buf);
    d_w4.copy_from(w4_buf);
    d_row_sc.copy_from(row_sc);
    d_inv_perm.copy_from(inv_perm);
    d_logits.copy_from(init_logits);

    LmHeadTiered654Params lp{};
    lp.h_in_f16 = d_h_in.ptr;
    lp.w6_buf = d_w6.ptr;
    lp.w5_buf = d_w5.ptr;
    lp.w4_buf = d_w4.ptr;
    lp.row_sc = d_row_sc.ptr;
    lp.inv_perm = d_inv_perm.ptr;
    lp.logits = d_logits.ptr;
    lp.g6_end_wg = g6_end_wg;
    lp.g5_end_wg = g5_end_wg;

    CHECK(launch_lm_head_tiered_654_1dispatch(lp, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    const std::vector<float> logits = d_logits.copy_to_host();

    // Verify inv_perm scatter touched every vocab slot with a finite value
    size_t sentinel_hits = 0;
    size_t non_finite = 0;
    for (float v : logits) {
        if (v == kSentinel) ++sentinel_hits;
        if (!std::isfinite(v)) ++non_finite;
    }
    CHECK(sentinel_hits == 0);
    CHECK(non_finite == 0);
    std::printf("  inv_perm scatter check: sentinel_hits=%zu non_finite=%zu\n",
                sentinel_hits, non_finite);

    // Per-tier CPU FP64 verification on boundary WGs (all 128 rows / all 4 waves per WG)
    struct TierSpec {
        const char* name;
        uint32_t bpw;
        uint32_t words_per_ring;
        uint32_t tier_wg_base;
        const uint32_t* buf;
        std::array<uint32_t, 2> wgs;
    };

    const std::array<TierSpec, 3> tiers = {{
        {"6b", 6u, kTier6WordsPerRing, 0u, w6_buf.data(), {0u, g6_end_wg - 1u}},
        {"5b", 5u, kTier5WordsPerRing, g6_end_wg, w5_buf.data(), {g6_end_wg, g5_end_wg - 1u}},
        {"4b", 4u, kTier4WordsPerRing, g5_end_wg, w4_buf.data(), {g5_end_wg, kLmHeadTotalWgs - 1u}},
    }};

    for (const auto& t : tiers) {
        std::vector<float> got_vals;
        std::vector<double> ref_vals;
        got_vals.reserve(t.wgs.size() * kLmHeadRowsPerWg);
        ref_vals.reserve(t.wgs.size() * kLmHeadRowsPerWg);

        const size_t row_stride_words =
            static_cast<size_t>(kLmHeadRingsPerRow) * t.words_per_ring;
        const uint32_t tier_row_base = t.tier_wg_base * kLmHeadRowsPerWg;

        for (uint32_t wg : t.wgs) {
            for (uint32_t j = 0u; j < kLmHeadRowsPerWg; ++j) {
                const uint32_t srow = wg * kLmHeadRowsPerWg + j;
                const uint32_t lrow = srow - tier_row_base;
                const uint32_t orig_id = inv_perm[srow];
                got_vals.push_back(logits[orig_id]);
                ref_vals.push_back(cpu_lm_head_row_fp64(
                    h_in_f16.data(),
                    t.buf + static_cast<size_t>(lrow) * row_stride_words,
                    t.bpw,
                    row_sc[srow]));
            }
        }

        const ErrorMetrics em = compute_metrics(got_vals, ref_vals);
        std::printf("  tier %s (wgs %u,%u; %zu rows): rel_l2=%.3e max_abs=%.3e ulp_diffs=%zu\n",
                    t.name, t.wgs[0], t.wgs[1], got_vals.size(),
                    em.rel_l2, em.max_abs, em.ulp_diffs);
        CHECK(em.rel_l2 < 1e-5);
    }
}

// ----------------------------------------------------------------------------
// (d) launch_fused_dlc_gemv_lora_w32 GPU Parity (DLC=1 + delta*=128 B)
// ----------------------------------------------------------------------------
void test_fused_dlc_gemv_lora_gpu_parity() {
    std::printf("\n=== (d) launch_fused_dlc_gemv_lora_w32 (DLC=1, pad=+128B, r=32/0) ===\n");
    std::mt19937 rng(20260723u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    constexpr uint32_t kK = 768u;
    constexpr uint32_t kKf4 = kK / 4u;
    constexpr uint32_t kPadF4 = kFusedDlcCoprimePadF4; // +128 B = +8 float4
    constexpr uint32_t kStrideF4 = kKf4 + kPadF4;
    constexpr uint32_t kStrideF = kStrideF4 * 4u;

    struct Case {
        uint32_t M;
        uint32_t r;
        const char* name;
    };
    const std::array<Case, 3> cases = {{
        {128u, 32u, "M=128,K=768,pad=+128B,r=32"},
        {127u, 32u, "M=127(odd),K=768,pad=+128B,r=32"},
        {128u, 0u, "M=128,K=768,pad=+128B,r=0"},
    }};

    for (const auto& c : cases) {
        std::vector<float> W(static_cast<size_t>(c.M) * kStrideF,
                             std::numeric_limits<float>::quiet_NaN());
        for (uint32_t row = 0u; row < c.M; ++row) {
            float* wrow = W.data() + static_cast<size_t>(row) * kStrideF;
            for (uint32_t k = 0u; k < kK; ++k) {
                wrow[k] = dist(rng);
            }
        }
        std::vector<float> x(kK);
        for (float& v : x) v = dist(rng);

        std::vector<float> z(c.r);
        std::vector<float> B(static_cast<size_t>(c.M) * c.r);
        for (float& v : z) v = dist(rng);
        for (float& v : B) v = dist(rng);

        DevBuf<float> d_W(W.size());
        DevBuf<float> d_x(x.size());
        DevBuf<float> d_z(z.size());
        DevBuf<float> d_B(B.size());
        DevBuf<float> d_y(c.M);

        d_W.copy_from(W);
        d_x.copy_from(x);
        if (c.r > 0u) {
            d_z.copy_from(z);
            d_B.copy_from(B);
        }

        FusedDlcGemvLoraParams p{};
        p.W_stream = d_W.ptr;
        p.x_in = d_x.ptr;
        p.lora_z = (c.r > 0u) ? d_z.ptr : nullptr;
        p.lora_B = (c.r > 0u) ? d_B.ptr : nullptr;
        p.y_out = d_y.ptr;
        p.M = c.M;
        p.k_f4 = kKf4;
        p.k_stride_f4 = kStrideF4;
        p.lora_r = c.r;

        CHECK(launch_fused_dlc_gemv_lora_w32(p, nullptr));
        HIP_CHECK(hipDeviceSynchronize());

        const std::vector<float> got = d_y.copy_to_host();
        std::vector<double> ref(c.M, 0.0);
        double max_rel = 0.0;
        for (uint32_t row = 0u; row < c.M; ++row) {
            const float* wrow = W.data() + static_cast<size_t>(row) * kStrideF;
            double acc = 0.0;
            for (uint32_t k = 0u; k < kK; ++k) {
                acc += static_cast<double>(wrow[k]) * static_cast<double>(x[k]);
            }
            double e = 0.0;
            if (c.r > 0u) {
                const float* brow = B.data() + static_cast<size_t>(row) * c.r;
                for (uint32_t j = 0u; j < c.r; ++j) {
                    e += static_cast<double>(brow[j]) * static_cast<double>(z[j]);
                }
            }
            ref[row] = acc + e;
            const double rel = std::fabs(static_cast<double>(got[row]) - ref[row]) /
                               std::max(std::fabs(ref[row]), 1.0);
            if (rel > max_rel) max_rel = rel;
        }
        const ErrorMetrics em = compute_metrics(got, ref);
        std::printf("  %s: rel_l2=%.3e max_rel=%.3e max_abs=%.3e ulp_diffs=%zu\n",
                    c.name, em.rel_l2, max_rel, em.max_abs, em.ulp_diffs);
        CHECK(em.rel_l2 < 1e-5);
        CHECK(max_rel < 1e-5);
    }
}

}  // namespace

int main() {
    std::printf("test_v7_rdna3_gpu_parity: Core-v7 K1s_int8, 6/5/4 lm_head & DLC GEMV LoRA GPU parity gate\n");

    int dev = 0;
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDevice(&dev));
    HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    std::printf("Device %d: %s (gcnArch=%s, waveSize=%d)\n",
                dev, prop.name, prop.gcnArchName, prop.warpSize);

    test_k1s_sudot4_gpu_parity();
    test_k1s_wmma_iu8_gpu_parity();
    test_lm_head_tiered_654_gpu_parity();
    test_fused_dlc_gemv_lora_gpu_parity();

    std::printf("\nSUMMARY: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

#endif  // HIP
