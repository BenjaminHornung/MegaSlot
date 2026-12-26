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
//   (e) Group A — Core-v7 16K L3-Resident Draft-Head (launch_draft_head_16k_argmax_prob)
//         - M in {1, 2, 4, 8} (+ M=33 multi-chunk boundary) across ALL 8 formats:
//           BF16, FP16, INT8, FP8-E4M3, FP8-E5M2, EXL3-6b, EXL3-5b, EXL3-4b
//         - draft_vocab in {16384, 1024, 513, 512, 17, 1} + D in {256, 128, 131}
//         - Exact top1_id (via non-identity local_to_global), top1_prob (abs_err < 1e-4),
//           tie-breaking, masked gid=0xFFFFFFFF, d_prob_out=nullptr, and fail-closed args
//
//   (f) Group D — Opus Paket #15 Post-Top-k Wiener Gate (nemochonk_router_thermo.hpp)
//         - __host__ __device__ GPU parity for post_topk_wiener_multiplier &
//           apply_post_topk_wiener_weights (E in {352, 512}, renormalize=false/true,
//           overflow-safe huge values, fail-closed NaN/Inf/negative/OOB/null)
//
//   (g) Group B — W22-3 Split-K 32-Head EDEN-Unbiased WMMA FA2 (nefon_core)
//         - Enabled with -DNEFON_V7_PARITY_LINK_NEFON_CORE=1 (requires linking
//           nefon_core instead of nemochonk_v7_rdna3_kernels.cu + hip_compat include)
//         - launch_dsa_sparse_mqa_k4v2 & launch_dsa_sparse_mqa_k4v2_dpos across
//           M in {4, 5, 7, 8, 16}, D=256, past_len=4096, topk=2048 (want_s > 1)
//         - Covers BOTH n_heads=32 (h32_splitk WMMA FA2!) and n_heads=16 (kvreuse
//           Split-K fallback; note h32_splitk requires 16 < n_heads <= 32)
//         - Includes B=4 continuous-batching d_row_lens + d_prefix_lens +
//           d_slot_phys_base + kv_row_cap + poisoned gaps + empty-split early-exit
//         - vs exact CPU FP64 EDEN ref: max_abs_err < 2e-3 & cosine_sim > 0.99999
//
//   (h) Group C — GPU Top-K Logprobs (launch_extract_topk_logprobs, 176 B/row)
//         - Enabled with -DNEFON_V7_PARITY_LINK_NEFON_CORE=1
//         - M in {1, 4, 7}, V=147456, top_k in {5, 20}
//         - target_id inside top-k, outside top-k, and d_target_ids=nullptr
//         - Tie-breaking, -INFINITY/NaN robustness, tail sentinel fill
//         - vs FP64 CPU log_softmax: max_abs_err < 1e-4
//
//   (i) Group D — W45-2 FAST_K4 EDEN-Unbiased WMMA FA2 (nefon_core, M=32, H=16)
//         - Explicitly sets NEFON_DSA_MQA_WMMA_FAST_K4=1 (leaves VLOOKAHEAD to env/default=1)
//         - launch_dsa_sparse_mqa_k4v2 & launch_dsa_sparse_mqa_k4v2_dpos (n_splits=1)
//         - Edge counts n_sel in {0, 1, 15, 16, 17, 127, 128, 129, 2048}
//         - Empty first/mid/last subtiles, mixed -1/OOB keys, all-invalid row, mixed h_cnt,
//           non-trivial d_head_alpha, shuffled topk_idx, and B-style remapped dpos layout
//         - vs exact CPU FP64 EDEN ref: max_abs <= 1e-2, rel_l2 <= 5e-3, cos > 0.9999
//
// Labelled "gpu" in CMake so CPU-safe `ctest -LE gpu` excludes it.
// ============================================================================

#include "nemochonk_draft_head_16k.hpp"
#include "nemochonk_router_thermo.hpp"
#include "nemochonk_v7_rdna3_kernels.cuh"

#if defined(NEFON_V7_PARITY_LINK_NEFON_CORE)
#include "nemochonk_kernels.cuh"
#endif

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

// ============================================================================
// Group A — Core-v7 16K L3-Resident Draft-Head GPU Parity
//   (launch_draft_head_16k_argmax_prob across all 8 WeightFormat codes)
// ============================================================================
namespace dh16 = hf::nemochonk::draft_head_16k;

std::vector<uint32_t> make_dh16_l2g(uint32_t draft_vocab, uint32_t full_vocab, uint32_t seed) {
    std::vector<uint32_t> l2g(draft_vocab, 0u);
    std::mt19937 rng(seed);
    if (draft_vocab <= full_vocab) {
        // Non-identity unique permutation mapped into [0, full_vocab)
        std::vector<uint32_t> pool(full_vocab);
        std::iota(pool.begin(), pool.end(), 0u);
        for (uint32_t i = 0u; i < draft_vocab; ++i) {
            std::uniform_int_distribution<uint32_t> pick(i, full_vocab - 1u);
            const uint32_t j = pick(rng);
            std::swap(pool[i], pool[j]);
            l2g[i] = pool[i];
        }
    }
    return l2g;
}

struct Dh16CaseRef {
    std::vector<int32_t> argmax_gid;
    std::vector<double> top1_prob;
    std::vector<double> margin;
};

struct Dh16Fixture {
    dh16::WeightFormat fmt = dh16::WeightFormat::Exl3_5b;
    uint32_t draft_vocab = 0u;
    uint32_t D = 0u;
    std::vector<uint8_t> weights;
    std::vector<float> row_scale;
    std::vector<uint32_t> l2g;
};

Dh16Fixture make_dh16_fixture(dh16::WeightFormat fmt,
                              uint32_t draft_vocab,
                              uint32_t D,
                              uint32_t seed,
                              bool make_unique_l2g = true) {
    using WF = dh16::WeightFormat;
    Dh16Fixture fx{};
    fx.fmt = fmt;
    fx.draft_vocab = draft_vocab;
    fx.D = D;
    uint64_t wb = 0ull;
    CHECK(dh16::checked_weight_bytes(fmt, draft_vocab, D, wb));
    fx.weights.resize(static_cast<size_t>(wb));

    std::mt19937 rng(seed);
    std::normal_distribution<float> ndist(0.0f, 0.25f);
    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::uniform_int_distribution<uint32_t> u8_dist(0u, 255u);
    std::uniform_int_distribution<uint32_t> u32_dist(0u, 0xFFFFFFFFu);
    std::uniform_real_distribution<float> sc_dist(0.05f, 0.35f);

    if (fmt == WF::Bf16) {
        for (size_t i = 0u; i < static_cast<size_t>(draft_vocab) * D; ++i) {
            const uint16_t b = dh16::f32_to_bf16_rne(ndist(rng));
            fx.weights[i * 2u] = static_cast<uint8_t>(b & 0xFFu);
            fx.weights[i * 2u + 1u] = static_cast<uint8_t>(b >> 8);
        }
    } else if (fmt == WF::Fp16) {
        for (size_t i = 0u; i < static_cast<size_t>(draft_vocab) * D; ++i) {
            const uint16_t h = dh16::f32_to_f16_rne(ndist(rng));
            fx.weights[i * 2u] = static_cast<uint8_t>(h & 0xFFu);
            fx.weights[i * 2u + 1u] = static_cast<uint8_t>(h >> 8);
        }
    } else if (fmt == WF::Int8) {
        for (uint8_t& b : fx.weights) {
            b = static_cast<uint8_t>(static_cast<int8_t>(i8_dist(rng)));
        }
    } else if (fmt == WF::Fp8E4M3) {
        for (uint8_t& b : fx.weights) {
            uint8_t x = static_cast<uint8_t>(u8_dist(rng));
            // Keep values well-scaled and strictly finite (avoid NaN 0x7F/0xFF and huge 448s)
            if (!dh16::fp8_e4m3fn_is_finite(x) || std::fabs(dh16::fp8_e4m3fn_to_f32(x)) > 16.0f) {
                x = 0x38u; // 1.0 in E4M3FN
            }
            b = x;
        }
    } else if (fmt == WF::Fp8E5M2) {
        for (uint8_t& b : fx.weights) {
            uint8_t x = static_cast<uint8_t>(u8_dist(rng));
            if (!dh16::fp8_e5m2_is_finite(x) || std::fabs(dh16::fp8_e5m2_to_f32(x)) > 16.0f) {
                x = 0x3Cu; // 1.0 in E5M2
            }
            b = x;
        }
    } else {
        for (size_t i = 0u; i < fx.weights.size() / 4u; ++i) {
            const uint32_t w = u32_dist(rng);
            std::memcpy(fx.weights.data() + i * 4u, &w, sizeof(uint32_t));
        }
    }

    if (dh16::format_has_row_scale(fmt)) {
        fx.row_scale.resize(draft_vocab);
        for (uint32_t r = 0u; r < draft_vocab; ++r) {
            float sc = sc_dist(rng);
            if (fmt == WF::Int8) sc *= 0.01f;
            if (fmt == WF::Fp8E4M3 || fmt == WF::Fp8E5M2) sc *= 0.1f;
            fx.row_scale[r] = sc;
        }
    }

    if (make_unique_l2g) {
        fx.l2g = make_dh16_l2g(draft_vocab, dh16::kFullVocab, seed ^ 0xD16Au);
    } else {
        fx.l2g.resize(draft_vocab);
        std::iota(fx.l2g.begin(), fx.l2g.end(), 100u);
    }
    return fx;
}

Dh16CaseRef compute_dh16_cpu_ref(const Dh16Fixture& fx,
                                 const std::vector<float>& h_in,
                                 uint32_t M) {
    using WF = dh16::WeightFormat;
    const uint32_t V = fx.draft_vocab;
    const uint32_t D = fx.D;
    const bool has_scale = dh16::format_has_row_scale(fx.fmt);
    const bool is_exl3 = dh16::format_is_exl3(fx.fmt);
    const uint32_t bpw = dh16::format_bits_per_weight(fx.fmt);
    const uint32_t wpr_w = is_exl3 ? dh16::exl3_weights_per_ring(D) : 0u;
    const uint32_t wpr_words = is_exl3 ? dh16::exl3_words_per_ring(fx.fmt, wpr_w) : 0u;
    const uint32_t rings = is_exl3 ? (D / wpr_w) : 0u;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(fx.weights.data());

    // Pre-decode weight rows once in FP32 so M in {1, 2, 4, 8} references stay fast.
    std::vector<float> row_buf(D);
    std::vector<double> logits(static_cast<size_t>(M) * V, 0.0);

    for (uint32_t r = 0u; r < V; ++r) {
        if (fx.fmt == WF::Bf16) {
            const uint16_t* wr = reinterpret_cast<const uint16_t*>(fx.weights.data()) +
                                 static_cast<size_t>(r) * D;
            for (uint32_t d = 0u; d < D; ++d) row_buf[d] = dh16::bf16_to_f32(wr[d]);
        } else if (fx.fmt == WF::Fp16) {
            const uint16_t* wr = reinterpret_cast<const uint16_t*>(fx.weights.data()) +
                                 static_cast<size_t>(r) * D;
            for (uint32_t d = 0u; d < D; ++d) row_buf[d] = dh16::f16_to_f32(wr[d]);
        } else if (fx.fmt == WF::Int8) {
            const int8_t* wr = reinterpret_cast<const int8_t*>(fx.weights.data()) +
                               static_cast<size_t>(r) * D;
            for (uint32_t d = 0u; d < D; ++d) row_buf[d] = static_cast<float>(wr[d]);
        } else if (fx.fmt == WF::Fp8E4M3) {
            const uint8_t* wr = fx.weights.data() + static_cast<size_t>(r) * D;
            for (uint32_t d = 0u; d < D; ++d) row_buf[d] = dh16::fp8_e4m3fn_to_f32(wr[d]);
        } else if (fx.fmt == WF::Fp8E5M2) {
            const uint8_t* wr = fx.weights.data() + static_cast<size_t>(r) * D;
            for (uint32_t d = 0u; d < D; ++d) row_buf[d] = dh16::fp8_e5m2_to_f32(wr[d]);
        } else {
            for (uint32_t ri = 0u; ri < rings; ++ri) {
                const uint32_t* ring = w_u32 + (static_cast<size_t>(r) * rings + ri) * wpr_words;
                for (uint32_t i = 0u; i < wpr_w; ++i) {
                    const uint32_t st = dh16::read_ring_state16(ring, bpw, wpr_w, i);
                    row_buf[ri * wpr_w + i] = dh16::decode_mul1_f32(st);
                }
            }
        }
        const double sc = has_scale ? static_cast<double>(fx.row_scale[r]) : 1.0;
        for (uint32_t m = 0u; m < M; ++m) {
            const float* hm = h_in.data() + static_cast<size_t>(m) * D;
            double acc = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                acc += static_cast<double>(row_buf[d]) * static_cast<double>(hm[d]);
            }
            logits[static_cast<size_t>(m) * V + r] = acc * sc;
        }
    }

    Dh16CaseRef ref{};
    ref.argmax_gid.assign(M, -1);
    ref.top1_prob.assign(M, 0.0);
    ref.margin.assign(M, 0.0);

    for (uint32_t m = 0u; m < M; ++m) {
        const double* row_l = logits.data() + static_cast<size_t>(m) * V;
        double best_v = -std::numeric_limits<double>::infinity();
        double second_v = -std::numeric_limits<double>::infinity();
        uint32_t best_g = dh16::kInvalidGlobalId;
        for (uint32_t r = 0u; r < V; ++r) {
            const double val = row_l[r];
            const uint32_t gid = fx.l2g[r];
            if (gid == dh16::kInvalidGlobalId || std::isnan(val)) continue;
            if (best_g == dh16::kInvalidGlobalId || val > best_v ||
                (val == best_v && gid < best_g)) {
                second_v = best_v;
                best_v = val;
                best_g = gid;
            } else if (val > second_v) {
                second_v = val;
            }
        }
        ref.argmax_gid[m] = (best_g == dh16::kInvalidGlobalId) ? -1 : static_cast<int32_t>(best_g);
        ref.margin[m] = std::isfinite(second_v) ? (best_v - second_v) : 1.0;

        double m_max = -std::numeric_limits<double>::infinity();
        for (uint32_t r = 0u; r < V; ++r) {
            const double val = row_l[r];
            if (!std::isnan(val) && val > m_max) m_max = val;
        }
        if (best_g != dh16::kInvalidGlobalId && std::isfinite(m_max)) {
            double s_exp = 0.0;
            for (uint32_t r = 0u; r < V; ++r) {
                const double val = row_l[r];
                if (std::isfinite(val)) s_exp += std::exp(val - m_max);
            }
            ref.top1_prob[m] = (s_exp > 0.0) ? (std::exp(best_v - m_max) / s_exp) : 0.0;
        }
    }
    return ref;
}

void run_dh16_case(dh16::WeightFormat fmt,
                   uint32_t draft_vocab,
                   uint32_t D,
                   const std::vector<uint32_t>& ms,
                   uint32_t seed,
                   const char* label) {
    const Dh16Fixture fx = make_dh16_fixture(fmt, draft_vocab, D, seed);
    const uint32_t max_m = *std::max_element(ms.begin(), ms.end());
    std::mt19937 rng(seed ^ 0x55AA1234u);
    const float h_std = 1.0f / std::sqrt(static_cast<float>(D));
    std::normal_distribution<float> hdist(0.0f, h_std);
    std::vector<float> h_in(static_cast<size_t>(max_m) * D);
    for (float& v : h_in) v = hdist(rng);

    const Dh16CaseRef ref = compute_dh16_cpu_ref(fx, h_in, max_m);

    // Ensure 16B-aligned device allocation for weights (hipMalloc is >=256B aligned)
    DevBuf<uint8_t> d_w(fx.weights.size());
    DevBuf<float> d_sc(fx.row_scale.size());
    DevBuf<uint32_t> d_l2g(fx.l2g.size());
    DevBuf<float> d_h(h_in.size());
    DevBuf<int32_t> d_argmax(max_m);
    DevBuf<float> d_prob(max_m);

    d_w.copy_from(fx.weights);
    if (!fx.row_scale.empty()) d_sc.copy_from(fx.row_scale);
    d_l2g.copy_from(fx.l2g);
    d_h.copy_from(h_in);

    double worst_prob_err = 0.0;
    size_t id_mismatches = 0u;
    for (uint32_t M : ms) {
        HIP_CHECK(hipMemset(d_argmax.ptr, 0xCC, static_cast<size_t>(M) * sizeof(int32_t)));
        HIP_CHECK(hipMemset(d_prob.ptr, 0x00, static_cast<size_t>(M) * sizeof(float)));
        const int rc = launch_draft_head_16k_argmax_prob(
            d_w.ptr,
            static_cast<int>(fmt),
            fx.row_scale.empty() ? nullptr : d_sc.ptr,
            d_l2g.ptr,
            d_h.ptr,
            static_cast<int>(M),
            static_cast<int>(D),
            static_cast<int>(draft_vocab),
            d_argmax.ptr,
            d_prob.ptr,
            nullptr);
        CHECK(rc == 0);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<int32_t> got_id = d_argmax.copy_to_host();
        std::vector<float> got_prob = d_prob.copy_to_host();
        for (uint32_t m = 0u; m < M; ++m) {
            if (got_id[m] != ref.argmax_gid[m]) ++id_mismatches;
            const double pe = std::fabs(static_cast<double>(got_prob[m]) - ref.top1_prob[m]);
            if (pe > worst_prob_err) worst_prob_err = pe;
        }
        // Verify d_prob_out = nullptr path produces identical argmax IDs
        HIP_CHECK(hipMemset(d_argmax.ptr, 0xDD, static_cast<size_t>(M) * sizeof(int32_t)));
        const int rc_noprob = launch_draft_head_16k_argmax_prob(
            d_w.ptr,
            static_cast<int>(fmt),
            fx.row_scale.empty() ? nullptr : d_sc.ptr,
            d_l2g.ptr,
            d_h.ptr,
            static_cast<int>(M),
            static_cast<int>(D),
            static_cast<int>(draft_vocab),
            d_argmax.ptr,
            nullptr,
            nullptr);
        CHECK(rc_noprob == 0);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<int32_t> got_id_np = d_argmax.copy_to_host();
        for (uint32_t m = 0u; m < M; ++m) {
            if (got_id_np[m] != ref.argmax_gid[m]) ++id_mismatches;
        }
    }
    double min_margin = std::numeric_limits<double>::infinity();
    for (double mg : ref.margin) min_margin = std::min(min_margin, mg);
    std::printf("  %s: id_mismatches=%zu max_prob_err=%.3e min_margin=%.3e\n",
                label, id_mismatches, worst_prob_err, min_margin);
    CHECK(id_mismatches == 0u);
    CHECK(worst_prob_err < 1e-4);
}

void test_draft_head_16k_gpu_parity() {
    using WF = dh16::WeightFormat;
    std::printf("\n=== (e) Group A: launch_draft_head_16k_argmax_prob (all 8 formats, M=1,2,4,8) ===\n");

    const std::vector<uint32_t> ms_all = {1u, 2u, 4u, 8u};
    run_dh16_case(WF::Bf16,    1024u, 256u, ms_all, 20261901u, "BF16    V=1024  D=256 M=1,2,4,8");
    run_dh16_case(WF::Fp16,    1024u, 256u, ms_all, 20261902u, "FP16    V=1024  D=256 M=1,2,4,8");
    run_dh16_case(WF::Int8,    1024u, 256u, ms_all, 20261903u, "INT8    V=1024  D=256 M=1,2,4,8");
    run_dh16_case(WF::Fp8E4M3, 1024u, 256u, ms_all, 20261904u, "FP8E4M3 V=1024  D=256 M=1,2,4,8");
    run_dh16_case(WF::Fp8E5M2, 1024u, 256u, ms_all, 20261905u, "FP8E5M2 V=1024  D=256 M=1,2,4,8");
    run_dh16_case(WF::Exl3_6b, 1024u, 256u, ms_all, 20261906u, "EXL3-6b V=1024  D=256 M=1,2,4,8");
    run_dh16_case(WF::Exl3_5b, 1024u, 256u, ms_all, 20261907u, "EXL3-5b V=1024  D=256 M=1,2,4,8");
    run_dh16_case(WF::Exl3_4b, 1024u, 256u, ms_all, 20261908u, "EXL3-4b V=1024  D=256 M=1,2,4,8");

    // Production 16K vocab size (EXL3-5b ring256, 2.5 MiB @ D=256) + 512 + non-pow2 edges
    run_dh16_case(WF::Exl3_5b, 16384u, 256u, ms_all, 20261909u, "EXL3-5b V=16384 D=256 M=1,2,4,8");
    run_dh16_case(WF::Fp16,      512u, 256u, ms_all, 20261910u, "FP16    V=512   D=256 M=1,2,4,8");
    run_dh16_case(WF::Int8,      512u, 256u, ms_all, 20261911u, "INT8    V=512   D=256 M=1,2,4,8");
    run_dh16_case(WF::Exl3_5b,   513u, 256u, ms_all, 20261912u, "EXL3-5b V=513   D=256 M=1,2,4,8 (non-pow2)");
    run_dh16_case(WF::Bf16,       17u, 131u, ms_all, 20261913u, "BF16    V=17    D=131 M=1,2,4,8 (scalar fallback)");
    run_dh16_case(WF::Int8,      513u, 131u, ms_all, 20261914u, "INT8    V=513   D=131 M=1,2,4,8 (scalar fallback)");
    run_dh16_case(WF::Exl3_5b,   257u, 128u, ms_all, 20261915u, "EXL3-5b V=257   D=128 M=1,2,4,8 (generic ring)");
    run_dh16_case(WF::Fp16,        1u, 256u, {1u, 2u}, 20261916u, "FP16    V=1     D=256 M=1,2 (single row)");
    // Multi-chunk loop boundary (kDh16MaxChunkM = 32 -> M = 33 triggers 2nd chunk)
    run_dh16_case(WF::Bf16,       64u,  64u, {33u},    20261917u, "BF16    V=64    D=64  M=33 (multi-chunk)");

    // Masked global ID (0xFFFFFFFFu) skipping & deterministic tie-breaking (smaller global ID wins)
    {
        constexpr uint32_t V = 16u;
        constexpr uint32_t D = 16u;
        std::vector<uint16_t> w_fp16(static_cast<size_t>(V) * D, dh16::f32_to_f16_rne(0.0f));
        // Rows 2, 5, 9 all produce identical max logit = 16.0; row 9 is masked out, row 5 has smaller gid than row 2.
        for (uint32_t r : {2u, 5u, 9u}) {
            for (uint32_t d = 0u; d < D; ++d) {
                w_fp16[static_cast<size_t>(r) * D + d] = dh16::f32_to_f16_rne(1.0f);
            }
        }
        std::vector<float> h(D, 1.0f);
        std::vector<uint32_t> l2g(V);
        std::iota(l2g.begin(), l2g.end(), 1000u);
        l2g[2] = 5000u;
        l2g[5] = 2000u;
        l2g[9] = dh16::kInvalidGlobalId;

        DevBuf<uint16_t> d_w(w_fp16.size());
        DevBuf<uint32_t> d_l2g(l2g.size());
        DevBuf<float> d_h(h.size());
        DevBuf<int32_t> d_out(1u);
        d_w.copy_from(w_fp16);
        d_l2g.copy_from(l2g);
        d_h.copy_from(h);

        CHECK(launch_draft_head_16k_argmax_prob(
                  d_w.ptr, static_cast<int>(WF::Fp16), nullptr, d_l2g.ptr, d_h.ptr,
                  1, static_cast<int>(D), static_cast<int>(V), d_out.ptr, nullptr, nullptr) == 0);
        HIP_CHECK(hipDeviceSynchronize());
        const int32_t got = d_out.copy_to_host()[0];
        std::printf("  tie-break + masked gid: got=%d expected=2000\n", got);
        CHECK(got == 2000);

        // Fail-closed validation checks
        CHECK(launch_draft_head_16k_argmax_prob(
                  d_w.ptr, 99, nullptr, d_l2g.ptr, d_h.ptr,
                  1, static_cast<int>(D), static_cast<int>(V), d_out.ptr, nullptr, nullptr) == -1);
        CHECK(launch_draft_head_16k_argmax_prob(
                  d_w.ptr, static_cast<int>(WF::Int8), nullptr, d_l2g.ptr, d_h.ptr,
                  1, static_cast<int>(D), static_cast<int>(V), d_out.ptr, nullptr, nullptr) == -1);
        CHECK(launch_draft_head_16k_argmax_prob(
                  d_w.ptr, static_cast<int>(WF::Exl3_5b), d_h.ptr, d_l2g.ptr, d_h.ptr,
                  1, 17, static_cast<int>(V), d_out.ptr, nullptr, nullptr) == -1);
        CHECK(launch_draft_head_16k_argmax_prob(
                  d_w.ptr, static_cast<int>(WF::Fp16), nullptr, d_l2g.ptr, d_h.ptr,
                  0, static_cast<int>(D), static_cast<int>(V), d_out.ptr, nullptr, nullptr) == -1);
    }
}

// ============================================================================
// Group D — Opus Paket #15 Post-Top-k Wiener Gate (GPU + Host Parity)
//   (hf::nemochonk::router_thermo::{post_topk_wiener_multiplier,
//    apply_post_topk_wiener_weights} — ROUTER_THERMO_HD)
// ============================================================================
namespace rt = hf::nemochonk::router_thermo;

__global__ void wiener_multiplier_test_kernel(
    const float* __restrict__ d_v,
    const float* __restrict__ d_norm2,
    float* __restrict__ d_out,
    int n)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        d_out[i] = rt::post_topk_wiener_multiplier(d_v[i], d_norm2[i]);
    }
}

__global__ void wiener_apply_test_kernel(
    float* __restrict__ d_weights,
    const int32_t* __restrict__ d_ids,
    int M, int k,
    const float* __restrict__ d_noise_var,
    const float* __restrict__ d_signal_norm2,
    int renormalize,
    int num_experts,
    int32_t* __restrict__ d_shrunk_out)
{
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m < M) {
        d_shrunk_out[m] = rt::apply_post_topk_wiener_weights(
            d_weights + static_cast<size_t>(m) * k,
            d_ids + static_cast<size_t>(m) * k,
            k,
            d_noise_var,
            d_signal_norm2,
            renormalize != 0,
            num_experts);
    }
}

void test_wiener_gate_gpu_parity() {
    std::printf("\n=== (f) Group D: Opus Paket #15 Post-Top-k Wiener Gate (GPU + Host Parity) ===\n");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    // 1. Elementwise multiplier parity including overflow-safe huge values & fail-closed edges
    const std::vector<float> v_vals = {
        0.0f, -0.5f, 1e-6f, 0.015625f, 0.5f, 1.0f, 4.0f, 1e6f,
        1e38f, 3e38f, qnan, inf, -inf, 0.25f, 0.25f, 0.25f
    };
    const std::vector<float> n2_vals = {
        1.0f, 1.0f, 1.0f, 4.0f, 0.5f, 1.0f, 1.0f, 1.0f,
        3e38f, 1e38f, 1.0f, 1.0f, 1.0f, 0.0f, 1e-13f, qnan
    };
    const int n = static_cast<int>(v_vals.size());

    DevBuf<float> d_v(v_vals.size());
    DevBuf<float> d_n2(n2_vals.size());
    DevBuf<float> d_mult(v_vals.size());
    d_v.copy_from(v_vals);
    d_n2.copy_from(n2_vals);

    wiener_multiplier_test_kernel<<<1u, 32u, 0, nullptr>>>(d_v.ptr, d_n2.ptr, d_mult.ptr, n);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    const std::vector<float> got_mult = d_mult.copy_to_host();

    double max_err = 0.0;
    for (int i = 0; i < n; ++i) {
        const float v = v_vals[i];
        const float n2 = n2_vals[i];
        double ref = 1.0;
        if (std::isfinite(v) && v > 0.0f && std::isfinite(n2) && n2 > rt::kWienerMinSignalNorm2) {
            ref = static_cast<double>(n2) / (static_cast<double>(n2) + static_cast<double>(v));
        }
        const double err = std::fabs(static_cast<double>(got_mult[i]) - ref);
        if (err > max_err) max_err = err;
        CHECK(got_mult[i] == rt::post_topk_wiener_multiplier(v, n2));
    }
    std::printf("  wiener multiplier (%d edge cases): max_abs_err=%.3e\n", n, max_err);
    CHECK(max_err < 1e-6);

    // 2. apply_post_topk_wiener_weights GPU vs Host parity (E=512 and E=352, renorm=0/1)
    constexpr int M = 8;
    constexpr int K = 10;
    constexpr int E = 512;
    std::mt19937 rng(20261501u);
    std::uniform_real_distribution<float> w_dist(0.05f, 0.4f);
    std::uniform_real_distribution<float> v_dist(0.0f, 1.5f);
    std::uniform_real_distribution<float> n2_dist(0.2f, 5.0f);
    std::uniform_int_distribution<int32_t> id_dist(0, E - 1);

    std::vector<float> noise(E), norm2(E);
    for (int e = 0; e < E; ++e) {
        noise[e] = v_dist(rng);
        norm2[e] = n2_dist(rng);
    }
    // Inject fail-closed entries
    noise[0] = 0.0f;
    noise[1] = qnan;
    norm2[2] = 0.0f;

    std::vector<float> w0(static_cast<size_t>(M) * K);
    std::vector<int32_t> ids(static_cast<size_t>(M) * K);
    for (int i = 0; i < M * K; ++i) {
        w0[i] = w_dist(rng);
        ids[i] = id_dist(rng);
    }
    ids[0] = 0;   // zero noise -> identity
    ids[1] = 1;   // NaN noise -> fail closed
    ids[2] = 2;   // zero norm2 -> fail closed
    ids[3] = 400; // OOB when num_experts == 352
    ids[4] = -3;  // negative ID -> fail closed

    DevBuf<float> d_noise(noise.size());
    DevBuf<float> d_norm2(norm2.size());
    DevBuf<int32_t> d_ids(ids.size());
    DevBuf<float> d_w(w0.size());
    DevBuf<int32_t> d_shrunk(M);
    d_noise.copy_from(noise);
    d_norm2.copy_from(norm2);
    d_ids.copy_from(ids);

    for (int num_exp : {512, 352}) {
        for (int renorm : {0, 1}) {
            std::vector<float> w_host = w0;
            std::vector<int32_t> shrunk_host(M, 0);
            for (int m = 0; m < M; ++m) {
                shrunk_host[m] = rt::apply_post_topk_wiener_weights(
                    w_host.data() + m * K, ids.data() + m * K, K,
                    noise.data(), norm2.data(), renorm != 0, num_exp);
            }
            d_w.copy_from(w0);
            wiener_apply_test_kernel<<<1u, 32u, 0, nullptr>>>(
                d_w.ptr, d_ids.ptr, M, K, d_noise.ptr, d_norm2.ptr, renorm, num_exp, d_shrunk.ptr);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipDeviceSynchronize());

            const std::vector<float> w_gpu = d_w.copy_to_host();
            const std::vector<int32_t> ids_gpu = d_ids.copy_to_host();
            const std::vector<int32_t> shrunk_gpu = d_shrunk.copy_to_host();

            const ErrorMetrics em = compute_metrics(w_gpu, w_host);
            std::printf("  wiener apply E=%d renorm=%d: max_abs=%.3e ulp_diffs=%zu\n",
                        num_exp, renorm, em.max_abs, em.ulp_diffs);
            CHECK(em.max_abs < 1e-6);
            CHECK(ids_gpu == ids); // Top-k selection never modified
            CHECK(shrunk_gpu == shrunk_host);
        }
    }
}

#if defined(NEFON_V7_PARITY_LINK_NEFON_CORE)
// ============================================================================
// Group B — W22-3 Split-K 32-Head EDEN-Unbiased WMMA FA2 GPU Parity
//   (launch_dsa_sparse_mqa_k4v2 & launch_dsa_sparse_mqa_k4v2_dpos)
// ============================================================================
namespace eden_ref {

constexpr uint32_t kRoleKey = 0x4B455931u;
constexpr uint32_t kRoleValue = 0x56414C31u;
constexpr uint64_t kDefaultSeed = 0x4544454E5F4B5631ULL;
constexpr size_t kRowBytes = static_cast<size_t>(hf::nemochonk::dsa_kv_row_stride_k4v2(256));

constexpr std::array<double, 4> kLloydMax2b = {
    -1.5104176, -0.4527800, 0.4527800, 1.5104176
};

constexpr std::array<double, 16> kLloydMax4b = {
    -2.7325896, -2.0690172, -1.6180464, -1.2562312,
    -0.9423405, -0.6567591, -0.3880483, -0.1283950,
     0.1283950,  0.3880483,  0.6567591,  0.9423405,
     1.2562312,  1.6180464,  2.0690172,  2.7325896
};

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void build_signs_256(uint32_t layer_idx, uint32_t role_tag, double out_s[256]) noexcept {
    uint64_t state = kDefaultSeed ^
                     (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL) ^
                     (static_cast<uint64_t>(role_tag) * 0x94D049BB133111EBULL);
    for (int c = 0; c < 4; ++c) {
        const uint64_t bits = splitmix64(state);
        for (int b = 0; b < 64; ++b) {
            out_s[c * 64 + b] = ((bits >> b) & 1ULL) ? 1.0 : -1.0;
        }
    }
}

void wht256_fp64_inplace(double v[256]) noexcept {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr double kInvSqrt256 = 0.0625;
    for (int i = 0; i < 256; ++i) v[i] *= kInvSqrt256;
}

void decode_eden_row(const uint8_t* row, double k_rot[256], double v_rot[256]) noexcept {
    uint16_t ks_bits = 0u, vs_bits = 0u;
    std::memcpy(&ks_bits, row + 192u, sizeof(uint16_t));
    std::memcpy(&vs_bits, row + 208u, sizeof(uint16_t));
    const double ks = ((ks_bits & 0x7C00u) == 0x7C00u) ? 0.0
                      : static_cast<double>(li8::f16_bits_to_f32(ks_bits));
    const double vs = ((vs_bits & 0x7C00u) == 0x7C00u) ? 0.0
                      : static_cast<double>(li8::f16_bits_to_f32(vs_bits));
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t kp = 0u;
        uint16_t vp = 0u;
        std::memcpy(&kp, row + lane * 4, sizeof(uint32_t));
        std::memcpy(&vp, row + 128 + lane * 2, sizeof(uint16_t));
        for (int j = 0; j < 8; ++j) {
            k_rot[lane * 8 + j] = kLloydMax4b[(kp >> (j * 4)) & 0x0Fu] * ks;
            v_rot[lane * 8 + j] = kLloydMax2b[(vp >> (j * 2)) & 0x03u] * vs;
        }
    }
}

std::vector<double> cpu_mqa_eden_fp64_ref(
    const std::vector<float>& q_in,
    const std::vector<uint8_t>& kv_bytes,
    const int32_t* topk_idx,
    const int32_t* topk_counts,
    int past_len, int M, int n_heads, int topk_cap, float scale,
    uint32_t layer_idx,
    const float* head_alpha = nullptr,
    const int32_t* row_lens = nullptr,
    const int32_t* prefix_lens = nullptr,
    const int32_t* slot_phys_base = nullptr,
    int kv_row_cap = 0)
{
    constexpr int D = 256;
    double k_signs[256], v_signs[256];
    build_signs_256(layer_idx, kRoleKey, k_signs);
    build_signs_256(layer_idx, kRoleValue, v_signs);

    const int n_phys_rows = static_cast<int>(kv_bytes.size() / kRowBytes);
    std::vector<double> out(static_cast<size_t>(M) * n_heads * D, 0.0);
    std::vector<double> q_rot(static_cast<size_t>(n_heads) * D, 0.0);
    std::vector<double> m_acc(n_heads), l_acc(n_heads);
    std::vector<double> o_acc(static_cast<size_t>(n_heads) * D);
    double k_rot[256], v_rot[256];

    const bool use_remap = (prefix_lens != nullptr && slot_phys_base != nullptr);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n_heads; ++h) {
            const float* qp = q_in.data() + (static_cast<size_t>(m) * n_heads + h) * D;
            double* qr = q_rot.data() + static_cast<size_t>(h) * D;
            const double hs = head_alpha ? static_cast<double>(scale * head_alpha[h])
                                         : static_cast<double>(scale);
            for (int d = 0; d < D; ++d) qr[d] = static_cast<double>(qp[d]) * hs * k_signs[d];
            wht256_fp64_inplace(qr);
            m_acc[h] = -std::numeric_limits<double>::infinity();
            l_acc[h] = 0.0;
        }
        std::fill(o_acc.begin(), o_acc.end(), 0.0);

        const int seq_len = row_lens ? row_lens[m] : (past_len + m + 1);
        const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);
        const int n_sel = use_sparse
            ? (topk_counts ? std::min(topk_counts[m], topk_cap) : topk_cap)
            : seq_len;
        const int32_t* idx_row = use_sparse
            ? (topk_idx + static_cast<size_t>(m) * topk_cap) : nullptr;
        const int p_len = use_remap ? prefix_lens[m] : 0;
        const int s_base = use_remap ? slot_phys_base[m] : 0;

        for (int k_i = 0; k_i < n_sel; ++k_i) {
            const int32_t raw_p = use_sparse ? idx_row[k_i] : k_i;
            if (raw_p < 0 || raw_p >= seq_len) continue;
            const int32_t phys_p = use_remap
                ? ((raw_p < p_len) ? raw_p : (s_base + (raw_p - p_len)))
                : raw_p;
            if (phys_p < 0 || phys_p >= n_phys_rows || (kv_row_cap > 0 && phys_p >= kv_row_cap)) {
                continue;
            }
            decode_eden_row(kv_bytes.data() + static_cast<size_t>(phys_p) * kRowBytes, k_rot, v_rot);
            for (int h = 0; h < n_heads; ++h) {
                const double* qr = q_rot.data() + static_cast<size_t>(h) * D;
                double sc = 0.0;
                for (int d = 0; d < D; ++d) sc += qr[d] * k_rot[d];
                const double m_new = std::max(m_acc[h], sc);
                const double alpha = (l_acc[h] > 0.0) ? std::exp(m_acc[h] - m_new) : 0.0;
                const double p_wt = std::exp(sc - m_new);
                double* oa = o_acc.data() + static_cast<size_t>(h) * D;
                for (int d = 0; d < D; ++d) oa[d] = oa[d] * alpha + p_wt * v_rot[d];
                m_acc[h] = m_new;
                l_acc[h] = l_acc[h] * alpha + p_wt;
            }
        }
        for (int h = 0; h < n_heads; ++h) {
            double* oa = o_acc.data() + static_cast<size_t>(h) * D;
            double* dst = out.data() + (static_cast<size_t>(m) * n_heads + h) * D;
            if (l_acc[h] > 0.0) {
                wht256_fp64_inplace(oa);
                const double inv = 1.0 / l_acc[h];
                for (int d = 0; d < D; ++d) dst[d] = (oa[d] * v_signs[d]) * inv;
            }
        }
    }
    return out;
}

double cosine_sim(const std::vector<float>& got, const std::vector<double>& ref) {
    double dot = 0.0, ng = 0.0, nr = 0.0;
    const size_t n = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    const double denom = std::sqrt(ng) * std::sqrt(nr);
    return (denom > 0.0) ? (dot / denom) : 0.0;
}

}  // namespace eden_ref

void test_dsa_w22_splitk_h32_eden_gpu_parity() {
    std::printf("\n=== (g) Group B: W22-3 Split-K 32H EDEN-Unbiased WMMA FA2 (M=4,5,7,8,16) ===\n");
    constexpr int D = 256;
    constexpr int PAST_LEN = 4096;
    constexpr int TOPK = 2048;
    constexpr uint32_t LAYER_IDX = 13u;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const std::array<int, 5> ms = {4, 5, 7, 8, 16};

    std::mt19937 rng(20262203u);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    // 1. Standard contiguous KV layout: launch_dsa_sparse_mqa_k4v2 & _dpos
    //    NOTE: h32_splitk requires 16 < n_heads <= 32, so test n_heads=32 (WMMA FA2) AND n_heads=16 (fallback).
    constexpr int MAX_M = 16;
    constexpr int TOTAL_ROWS = PAST_LEN + MAX_M;
    std::vector<float> h_k(static_cast<size_t>(TOTAL_ROWS) * D);
    std::vector<float> h_v(static_cast<size_t>(TOTAL_ROWS) * D);
    for (float& x : h_k) x = ndist(rng);
    for (float& x : h_v) x = ndist(rng);

    DevBuf<float> d_k(h_k.size());
    DevBuf<float> d_v(h_v.size());
    DevBuf<uint8_t> d_kv(static_cast<size_t>(TOTAL_ROWS) * eden_ref::kRowBytes);
    d_k.copy_from(h_k);
    d_v.copy_from(h_v);
    hf::nemochonk::launch_dsa_kv_quant_store_k4v2(
        d_k.ptr, d_v.ptr, d_kv.ptr, 0, TOTAL_ROWS, TOTAL_ROWS, D, nullptr, true, LAYER_IDX);
    HIP_CHECK(hipDeviceSynchronize());
    const std::vector<uint8_t> h_kv = d_kv.copy_to_host();

    const int32_t past_len_val = PAST_LEN;
    DevBuf<int32_t> d_past(1u);
    d_past.copy_from_ptr(&past_len_val, 1u);

    for (int n_heads : {32, 16}) {
        std::vector<float> h_alpha(n_heads);
        for (int h = 0; h < n_heads; ++h) h_alpha[h] = 0.75f + 0.015f * static_cast<float>(h);
        DevBuf<float> d_alpha(h_alpha.size());
        d_alpha.copy_from(h_alpha);

        for (int M : ms) {
            const int want_s = hf::nemochonk::compute_dsa_mqa_splits_bucketed(TOPK, M, D, n_heads);
            CHECK(want_s > 1);
            std::vector<float> h_q(static_cast<size_t>(M) * n_heads * D);
            for (float& x : h_q) x = ndist(rng);

            std::vector<int32_t> h_topk(static_cast<size_t>(M) * TOPK);
            std::vector<int32_t> h_cnt(M, TOPK);
            for (int m = 0; m < M; ++m) {
                const int seq_len = PAST_LEN + m + 1;
                std::vector<int32_t> perm(seq_len);
                std::iota(perm.begin(), perm.end(), 0);
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int i = 0; i < TOPK; ++i) h_topk[static_cast<size_t>(m) * TOPK + i] = perm[i];
                if (m == M - 1) h_cnt[m] = 1973; // Non-TK=128 tail check
            }

            DevBuf<float> d_q(h_q.size());
            DevBuf<int32_t> d_topk(h_topk.size());
            DevBuf<int32_t> d_cnt(h_cnt.size());
            DevBuf<float> d_out(static_cast<size_t>(M) * n_heads * D);
            d_q.copy_from(h_q);
            d_topk.copy_from(h_topk);
            d_cnt.copy_from(h_cnt);

            const std::vector<double> ref = eden_ref::cpu_mqa_eden_fp64_ref(
                h_q, h_kv, h_topk.data(), h_cnt.data(),
                PAST_LEN, M, n_heads, TOPK, scale, LAYER_IDX, h_alpha.data());

            // (1) Non-dpos launcher
            HIP_CHECK(hipMemset(d_out.ptr, 0, d_out.count * sizeof(float)));
            hf::nemochonk::launch_dsa_sparse_mqa_k4v2(
                d_q.ptr, d_kv.ptr, d_topk.ptr, d_cnt.ptr, d_out.ptr,
                PAST_LEN, M, n_heads, D, TOPK, scale, nullptr, d_alpha.ptr, true, LAYER_IDX);
            HIP_CHECK(hipDeviceSynchronize());
            const std::vector<float> got_eager = d_out.copy_to_host();
            const ErrorMetrics em_e = compute_metrics(got_eager, ref);
            const double cos_e = eden_ref::cosine_sim(got_eager, ref);

            // (2) dpos Split-K launcher (exact want_s)
            HIP_CHECK(hipMemset(d_out.ptr, 0, d_out.count * sizeof(float)));
            hf::nemochonk::launch_dsa_sparse_mqa_k4v2_dpos(
                d_q.ptr, d_kv.ptr, d_topk.ptr, d_cnt.ptr, d_out.ptr,
                d_past.ptr, want_s, n_heads, D, TOPK, scale, nullptr,
                M, nullptr, d_alpha.ptr, true, LAYER_IDX);
            HIP_CHECK(hipDeviceSynchronize());
            const std::vector<float> got_dpos = d_out.copy_to_host();
            const ErrorMetrics em_d = compute_metrics(got_dpos, ref);
            const double cos_d = eden_ref::cosine_sim(got_dpos, ref);

            std::printf("  H=%d M=%2d S=%2d: eager(max=%.3e cos=%.7f) dpos(max=%.3e cos=%.7f)\n",
                        n_heads, M, want_s, em_e.max_abs, cos_e, em_d.max_abs, cos_d);
            CHECK(em_e.max_abs < 2e-3);
            CHECK(cos_e > 0.99999);
            CHECK(em_d.max_abs < 2e-3);
            CHECK(cos_d > 0.99999);
        }
    }

    // 2. B=4 continuous-batching remapped layout (non-uniform d_row_lens + d_prefix_lens
    //    + d_slot_phys_base + kv_row_cap + poisoned gap rows + empty-split early-exit)
    {
        constexpr int n_heads = 32;
        constexpr int kPrefixMax = 1024;
        constexpr int kSlotStride = 2688; // 2560 usable suffix + 128 poisoned guard rows
        constexpr int kSlotUsable = 2560;
        constexpr int kNumPhysRows = kPrefixMax + 4 * kSlotStride;

        // Poison guard rows with 0x55 (finite FP16 scale 0x5555 = 85.3, non-zero K4/V2 codes)
        std::vector<uint8_t> h_kv_batch(static_cast<size_t>(kNumPhysRows) * eden_ref::kRowBytes, 0x55u);
        // Copy valid EDEN rows into shared prefix and 4 disjoint physical slot suffix pools
        const size_t copy_pfx = static_cast<size_t>(kPrefixMax) * eden_ref::kRowBytes;
        std::memcpy(h_kv_batch.data(), h_kv.data(), copy_pfx);
        for (int slot = 0; slot < 4; ++slot) {
            const int src_row = 1024 + slot * 128;
            CHECK(src_row + kSlotUsable <= TOTAL_ROWS);
            const size_t dst_off = static_cast<size_t>(kPrefixMax + slot * kSlotStride) * eden_ref::kRowBytes;
            const size_t src_off = static_cast<size_t>(src_row) * eden_ref::kRowBytes;
            std::memcpy(h_kv_batch.data() + dst_off, h_kv.data() + src_off,
                        static_cast<size_t>(kSlotUsable) * eden_ref::kRowBytes);
        }
        DevBuf<uint8_t> d_kv_batch(h_kv_batch.size());
        d_kv_batch.copy_from(h_kv_batch);

        for (int M : ms) {
            const int want_s = hf::nemochonk::compute_dsa_mqa_splits_bucketed(TOPK, M, D, n_heads);
            std::vector<float> h_q(static_cast<size_t>(M) * n_heads * D);
            for (float& x : h_q) x = ndist(rng);

            std::vector<int32_t> row_lens(M), prefix_lens(M), slot_phys_base(M), cnts(M, TOPK);
            std::vector<int32_t> topk(static_cast<size_t>(M) * TOPK, -1);
            for (int m = 0; m < M; ++m) {
                const int slot = m & 3;
                const int pfx = (slot == 0) ? 1024 : (slot == 1) ? 768 : (slot == 2) ? 896 : 640;
                // Mix sparse (>2048) and shorter (1280 <= 2048 -> dense + empty-split early-exit)
                const int len = (slot == 3) ? 1280 : (2177 + slot * 313 + (m / 4) * 19);
                prefix_lens[m] = pfx;
                row_lens[m] = len;
                slot_phys_base[m] = kPrefixMax + slot * kSlotStride;
                if (len > TOPK) {
                    std::vector<int32_t> perm(len);
                    std::iota(perm.begin(), perm.end(), 0);
                    std::shuffle(perm.begin(), perm.end(), rng);
                    const int use_k = (slot == 1) ? 1900 : TOPK;
                    cnts[m] = use_k;
                    for (int i = 0; i < use_k; ++i) topk[static_cast<size_t>(m) * TOPK + i] = perm[i];
                } else {
                    cnts[m] = len;
                }
            }

            DevBuf<float> d_q(h_q.size());
            DevBuf<int32_t> d_topk(topk.size());
            DevBuf<int32_t> d_cnts(cnts.size());
            DevBuf<int32_t> d_rl(row_lens.size());
            DevBuf<int32_t> d_pl(prefix_lens.size());
            DevBuf<int32_t> d_sb(slot_phys_base.size());
            DevBuf<float> d_out(static_cast<size_t>(M) * n_heads * D);

            d_q.copy_from(h_q);
            d_topk.copy_from(topk);
            d_cnts.copy_from(cnts);
            d_rl.copy_from(row_lens);
            d_pl.copy_from(prefix_lens);
            d_sb.copy_from(slot_phys_base);
            HIP_CHECK(hipMemset(d_out.ptr, 0, d_out.count * sizeof(float)));

            hf::nemochonk::launch_dsa_sparse_mqa_k4v2_dpos(
                d_q.ptr, d_kv_batch.ptr, d_topk.ptr, d_cnts.ptr, d_out.ptr,
                d_past.ptr, want_s, n_heads, D, TOPK, scale, nullptr,
                M, nullptr, nullptr, true, LAYER_IDX,
                d_rl.ptr, d_pl.ptr, d_sb.ptr, kNumPhysRows);
            HIP_CHECK(hipDeviceSynchronize());

            const std::vector<float> got = d_out.copy_to_host();
            const std::vector<double> ref = eden_ref::cpu_mqa_eden_fp64_ref(
                h_q, h_kv_batch, topk.data(), cnts.data(),
                PAST_LEN, M, n_heads, TOPK, scale, LAYER_IDX, nullptr,
                row_lens.data(), prefix_lens.data(), slot_phys_base.data(), kNumPhysRows);

            const ErrorMetrics em = compute_metrics(got, ref);
            const double cos = eden_ref::cosine_sim(got, ref);
            std::printf("  B=4 remap H=32 M=%2d S=%2d: max_abs=%.3e cos=%.7f\n",
                        M, want_s, em.max_abs, cos);
            CHECK(em.max_abs < 2e-3);
            CHECK(cos > 0.99999);
        }
    }
}

void test_dsa_w45_fast_k4_eden_gpu_parity() {
    setenv("NEFON_DSA_MQA_WMMA_FAST_K4", "1", 1);
    const char* vla_env = std::getenv("NEFON_DSA_MQA_FAST_K4_VLOOKAHEAD");
    std::printf("\n=== (i) W45-2: FAST_K4 EDEN-Unbiased WMMA FA2 (M=32, H=16, D=256, VLOOKAHEAD=%s) ===\n",
                (vla_env && vla_env[0]) ? vla_env : "1(default)");

    constexpr int D = 256;
    constexpr int M = 32;
    constexpr int n_heads = 16;
    constexpr int PAST_LEN = 4096;
    constexpr int TOPK = 2048;
    constexpr uint32_t LAYER_IDX = 13u;
    constexpr int TOTAL_ROWS = PAST_LEN + M;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const std::array<int, 9> edge_counts = {0, 1, 15, 16, 17, 127, 128, 129, 2048};

    CHECK(hf::nemochonk::compute_dsa_mqa_splits_bucketed(TOPK, M, D, n_heads) == 1);

    std::mt19937 rng(20264502u);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    std::vector<float> h_k(static_cast<size_t>(TOTAL_ROWS) * D);
    std::vector<float> h_v(static_cast<size_t>(TOTAL_ROWS) * D);
    std::vector<float> h_q(static_cast<size_t>(M) * n_heads * D);
    std::vector<float> h_alpha(n_heads);
    for (float& x : h_k) x = ndist(rng);
    for (float& x : h_v) x = ndist(rng);
    for (float& x : h_q) x = ndist(rng);
    for (int h = 0; h < n_heads; ++h) h_alpha[h] = 0.75f + 0.015f * static_cast<float>(h);

    DevBuf<float> d_k(h_k.size());
    DevBuf<float> d_v(h_v.size());
    DevBuf<float> d_q(h_q.size());
    DevBuf<float> d_alpha(h_alpha.size());
    DevBuf<uint8_t> d_kv(static_cast<size_t>(TOTAL_ROWS) * eden_ref::kRowBytes);
    DevBuf<float> d_out(static_cast<size_t>(M) * n_heads * D);
    d_k.copy_from(h_k);
    d_v.copy_from(h_v);
    d_q.copy_from(h_q);
    d_alpha.copy_from(h_alpha);
    hf::nemochonk::launch_dsa_kv_quant_store_k4v2(
        d_k.ptr, d_v.ptr, d_kv.ptr, 0, TOTAL_ROWS, TOTAL_ROWS, D, nullptr, true, LAYER_IDX);
    HIP_CHECK(hipDeviceSynchronize());
    const std::vector<uint8_t> h_kv = d_kv.copy_to_host();

    const int32_t past_len_val = PAST_LEN;
    DevBuf<int32_t> d_past(1u);
    d_past.copy_from_ptr(&past_len_val, 1u);

    for (int n_sel : edge_counts) {
        std::vector<int32_t> h_topk(static_cast<size_t>(M) * TOPK, -1);
        std::vector<int32_t> h_cnt(M, n_sel);
        for (int m = 0; m < M; ++m) {
            const int seq_len = PAST_LEN + m + 1;
            int32_t* row = h_topk.data() + static_cast<size_t>(m) * TOPK;
            if (n_sel > 0) {
                std::vector<int32_t> perm(seq_len);
                std::iota(perm.begin(), perm.end(), 0);
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int i = 0; i < n_sel; ++i) row[i] = perm[i];
            }
            if (n_sel >= 16 && m == 0) {
                for (int i = 0; i < 16; ++i) row[i] = -1; // empty first subtile (sub=0)
            }
            if (n_sel >= 64 && m == 1) {
                for (int i = 48; i < 64; ++i) row[i] = -1; // empty middle subtile (sub=3)
            }
            if (n_sel >= 128 && m == 2) {
                for (int i = 112; i < 128; ++i) row[i] = -1; // empty last subtile (sub=7)
            }
            if (n_sel >= 16 && m == 3) {
                for (int i = 0; i < n_sel; ++i) {
                    if ((i % 3) == 0) row[i] = -1;
                    else if ((i % 7) == 0) row[i] = seq_len + 5; // OOB key
                }
            }
            if (n_sel >= 1 && m == 4) {
                for (int i = 0; i < n_sel; ++i) row[i] = -1; // all-invalid row
            }
            if (n_sel == 2048) {
                if (m == 5) h_cnt[m] = 0;
                else if (m == 6) h_cnt[m] = 129;
                else if (m == 7) h_cnt[m] = 15;
            }
        }

        DevBuf<int32_t> d_topk(h_topk.size());
        DevBuf<int32_t> d_cnt(h_cnt.size());
        d_topk.copy_from(h_topk);
        d_cnt.copy_from(h_cnt);

        const std::vector<double> ref = eden_ref::cpu_mqa_eden_fp64_ref(
            h_q, h_kv, h_topk.data(), h_cnt.data(),
            PAST_LEN, M, n_heads, TOPK, scale, LAYER_IDX, h_alpha.data());

        HIP_CHECK(hipMemset(d_out.ptr, 0, d_out.count * sizeof(float)));
        hf::nemochonk::launch_dsa_sparse_mqa_k4v2(
            d_q.ptr, d_kv.ptr, d_topk.ptr, d_cnt.ptr, d_out.ptr,
            PAST_LEN, M, n_heads, D, TOPK, scale, nullptr, d_alpha.ptr, true, LAYER_IDX);
        HIP_CHECK(hipDeviceSynchronize());
        const std::vector<float> got_e = d_out.copy_to_host();
        const ErrorMetrics em_e = compute_metrics(got_e, ref);
        const double cos_e = eden_ref::cosine_sim(got_e, ref);

        HIP_CHECK(hipMemset(d_out.ptr, 0, d_out.count * sizeof(float)));
        hf::nemochonk::launch_dsa_sparse_mqa_k4v2_dpos(
            d_q.ptr, d_kv.ptr, d_topk.ptr, d_cnt.ptr, d_out.ptr,
            d_past.ptr, 1, n_heads, D, TOPK, scale, nullptr,
            M, nullptr, d_alpha.ptr, true, LAYER_IDX);
        HIP_CHECK(hipDeviceSynchronize());
        const std::vector<float> got_d = d_out.copy_to_host();
        const ErrorMetrics em_d = compute_metrics(got_d, ref);
        const double cos_d = eden_ref::cosine_sim(got_d, ref);

        std::printf("  n_sel=%4d: eager(max=%.3e rel=%.3e cos=%.7f) dpos(max=%.3e rel=%.3e cos=%.7f)\n",
                    n_sel, em_e.max_abs, em_e.rel_l2, cos_e, em_d.max_abs, em_d.rel_l2, cos_d);
        CHECK(em_e.max_abs <= 1e-2);
        CHECK(em_e.rel_l2 <= 5e-3);
        CHECK(em_d.max_abs <= 1e-2);
        CHECK(em_d.rel_l2 <= 5e-3);
        if (n_sel == 0) {
            CHECK(em_e.max_abs == 0.0);
            CHECK(em_d.max_abs == 0.0);
        } else {
            CHECK(cos_e > 0.9999);
            CHECK(cos_d > 0.9999);
            // Verify all-invalid row m=4 outputs exact zeros.
            double row4_max = 0.0;
            for (int i = 0; i < n_heads * D; ++i) {
                const size_t idx = static_cast<size_t>(4) * n_heads * D + i;
                row4_max = std::max(row4_max, std::fabs(static_cast<double>(got_e[idx])));
                row4_max = std::max(row4_max, std::fabs(static_cast<double>(got_d[idx])));
            }
            CHECK(row4_max == 0.0);
        }
    }

    // Remapped dpos layout (M=32, H=16, n_splits=1) with poisoned 0x55 gap rows + mixed sparse/dense
    {
        constexpr int kPrefixMax = 1024;
        constexpr int kSlotStride = 2688;
        constexpr int kSlotUsable = 2560;
        constexpr int kNumPhysRows = kPrefixMax + 4 * kSlotStride;
        std::vector<uint8_t> h_kv_batch(static_cast<size_t>(kNumPhysRows) * eden_ref::kRowBytes, 0x55u);
        std::memcpy(h_kv_batch.data(), h_kv.data(), static_cast<size_t>(kPrefixMax) * eden_ref::kRowBytes);
        for (int slot = 0; slot < 4; ++slot) {
            const int src_row = 1024 + slot * 128;
            const size_t dst_off = static_cast<size_t>(kPrefixMax + slot * kSlotStride) * eden_ref::kRowBytes;
            const size_t src_off = static_cast<size_t>(src_row) * eden_ref::kRowBytes;
            std::memcpy(h_kv_batch.data() + dst_off, h_kv.data() + src_off,
                        static_cast<size_t>(kSlotUsable) * eden_ref::kRowBytes);
        }
        DevBuf<uint8_t> d_kv_batch(h_kv_batch.size());
        d_kv_batch.copy_from(h_kv_batch);

        std::vector<int32_t> row_lens(M), prefix_lens(M), slot_phys_base(M), cnts(M, TOPK);
        std::vector<int32_t> topk(static_cast<size_t>(M) * TOPK, -1);
        for (int m = 0; m < M; ++m) {
            const int slot = m & 3;
            const int pfx = (slot == 0) ? 1024 : (slot == 1) ? 768 : (slot == 2) ? 896 : 640;
            const int len = (slot == 3) ? 1280 : (2177 + slot * 313 + (m / 4) * 19);
            prefix_lens[m] = pfx;
            row_lens[m] = len;
            slot_phys_base[m] = kPrefixMax + slot * kSlotStride;
            if (len > TOPK) {
                std::vector<int32_t> perm(len);
                std::iota(perm.begin(), perm.end(), 0);
                std::shuffle(perm.begin(), perm.end(), rng);
                const int use_k = (m == 0) ? 0 : (m == 1) ? 15 : (m == 2) ? 129 : TOPK;
                cnts[m] = use_k;
                for (int i = 0; i < use_k; ++i) topk[static_cast<size_t>(m) * TOPK + i] = perm[i];
                if (use_k >= 129) {
                    for (int i = 0; i < 16; ++i) topk[static_cast<size_t>(m) * TOPK + i] = -1;
                }
            } else {
                cnts[m] = len;
            }
        }
        DevBuf<int32_t> d_topk(topk.size());
        DevBuf<int32_t> d_cnts(cnts.size());
        DevBuf<int32_t> d_rl(row_lens.size());
        DevBuf<int32_t> d_pl(prefix_lens.size());
        DevBuf<int32_t> d_sb(slot_phys_base.size());
        d_topk.copy_from(topk);
        d_cnts.copy_from(cnts);
        d_rl.copy_from(row_lens);
        d_pl.copy_from(prefix_lens);
        d_sb.copy_from(slot_phys_base);

        HIP_CHECK(hipMemset(d_out.ptr, 0, d_out.count * sizeof(float)));
        hf::nemochonk::launch_dsa_sparse_mqa_k4v2_dpos(
            d_q.ptr, d_kv_batch.ptr, d_topk.ptr, d_cnts.ptr, d_out.ptr,
            d_past.ptr, 1, n_heads, D, TOPK, scale, nullptr,
            M, nullptr, d_alpha.ptr, true, LAYER_IDX,
            d_rl.ptr, d_pl.ptr, d_sb.ptr, kNumPhysRows);
        HIP_CHECK(hipDeviceSynchronize());

        const std::vector<float> got = d_out.copy_to_host();
        const std::vector<double> ref = eden_ref::cpu_mqa_eden_fp64_ref(
            h_q, h_kv_batch, topk.data(), cnts.data(),
            PAST_LEN, M, n_heads, TOPK, scale, LAYER_IDX, h_alpha.data(),
            row_lens.data(), prefix_lens.data(), slot_phys_base.data(), kNumPhysRows);
        const ErrorMetrics em = compute_metrics(got, ref);
        const double cos = eden_ref::cosine_sim(got, ref);
        std::printf("  remap dpos M=32 H=16 S=1: max_abs=%.3e rel=%.3e cos=%.7f\n",
                    em.max_abs, em.rel_l2, cos);
        CHECK(em.max_abs <= 1e-2);
        CHECK(em.rel_l2 <= 5e-3);
        CHECK(cos > 0.9999);
    }
}

// ============================================================================
// Group C — GPU Top-K Logprobs (launch_extract_topk_logprobs, 176 B/row)
// ============================================================================
void test_extract_topk_logprobs_gpu_parity() {
    using hf::nemochonk::TopKLogprobRowOut;
    static_assert(sizeof(TopKLogprobRowOut) == 176u, "TopKLogprobRowOut must be 176 B/row");
    std::printf("\n=== (h) Group C: launch_extract_topk_logprobs (176 B/row, V=147456, k=5,20) ===\n");

    constexpr int V = 147456;
    std::mt19937 rng(20261760u);
    std::normal_distribution<float> ndist(0.0f, 2.5f);

    for (int M : {1, 4, 7}) {
        std::vector<float> h_logits(static_cast<size_t>(M) * V);
        for (float& x : h_logits) x = ndist(rng);

        // Inject deterministic exact tie inside top-k and masked -inf / NaN entries on row 0
        h_logits[1000] = 25.0f;
        h_logits[500]  = 25.0f; // smaller ID (500) must precede 1000
        h_logits[992]  = -std::numeric_limits<float>::infinity();
        h_logits[993]  = std::numeric_limits<float>::quiet_NaN();
        // Force a known outside-top-k target token on odd rows and inside-top-k on even rows
        std::vector<int32_t> h_targets(M);
        for (int m = 0; m < M; ++m) {
            float* row = h_logits.data() + static_cast<size_t>(m) * V;
            if ((m & 1) == 0) {
                row[12345 + m] = 22.0f;
                h_targets[m] = 12345 + m; // inside top-k
            } else {
                row[V - 1 - m] = -3.5f;
                h_targets[m] = V - 1 - m; // outside top-k
            }
        }

        DevBuf<float> d_logits(h_logits.size());
        DevBuf<int32_t> d_targets(h_targets.size());
        DevBuf<TopKLogprobRowOut> d_out(M);
        d_logits.copy_from(h_logits);
        d_targets.copy_from(h_targets);

        for (int top_k : {5, 20}) {
            HIP_CHECK(hipMemset(d_out.ptr, 0, d_out.count * sizeof(TopKLogprobRowOut)));
            hf::nemochonk::launch_extract_topk_logprobs(
                d_logits.ptr, M, V, top_k, d_targets.ptr, d_out.ptr, nullptr);
            HIP_CHECK(hipDeviceSynchronize());
            const std::vector<TopKLogprobRowOut> got = d_out.copy_to_host();

            double worst_lp_err = 0.0;
            size_t mismatches = 0u;
            for (int m = 0; m < M; ++m) {
                const float* row = h_logits.data() + static_cast<size_t>(m) * V;
                double m_max = -std::numeric_limits<double>::infinity();
                std::vector<std::pair<float, int32_t>> cands;
                cands.reserve(V);
                for (int v = 0; v < V; ++v) {
                    const float lv = row[v];
                    if (std::isnan(lv)) continue;
                    if (lv > m_max) m_max = static_cast<double>(lv);
                    cands.emplace_back(lv, v);
                }
                double s_exp = 0.0;
                for (const auto& kv : cands) {
                    if (std::isfinite(kv.first)) s_exp += std::exp(static_cast<double>(kv.first) - m_max);
                }
                const double lse = m_max + std::log(s_exp);
                std::partial_sort(
                    cands.begin(), cands.begin() + top_k, cands.end(),
                    [](const auto& a, const auto& b) {
                        return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                    });

                const TopKLogprobRowOut& out_m = got[m];
                if (out_m.target_id != h_targets[m]) ++mismatches;
                const double tgt_ref = static_cast<double>(row[h_targets[m]]) - lse;
                worst_lp_err = std::max(
                    worst_lp_err, std::fabs(static_cast<double>(out_m.target_logprob) - tgt_ref));

                for (int i = 0; i < top_k; ++i) {
                    if (out_m.top_ids[i] != cands[i].second) ++mismatches;
                    const double lp_ref = static_cast<double>(cands[i].first) - lse;
                    worst_lp_err = std::max(
                        worst_lp_err, std::fabs(static_cast<double>(out_m.top_logprobs[i]) - lp_ref));
                    if (i + 1 < top_k) {
                        const bool ordered = (out_m.top_logprobs[i] > out_m.top_logprobs[i + 1]) ||
                                             (out_m.top_logprobs[i] == out_m.top_logprobs[i + 1] &&
                                              out_m.top_ids[i] < out_m.top_ids[i + 1]);
                        if (!ordered) ++mismatches;
                    }
                }
                for (int i = top_k; i < 20; ++i) {
                    if (out_m.top_ids[i] != -1 || out_m.top_logprobs[i] != -std::numeric_limits<float>::infinity()) {
                        ++mismatches;
                    }
                }
            }
            std::printf("  M=%d V=%d k=%2d: mismatches=%zu max_lp_err=%.3e\n",
                        M, V, top_k, mismatches, worst_lp_err);
            CHECK(mismatches == 0u);
            CHECK(worst_lp_err < 1e-4);
        }

        // Verify d_target_ids == nullptr path
        hf::nemochonk::launch_extract_topk_logprobs(
            d_logits.ptr, M, V, 5, nullptr, d_out.ptr, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        const std::vector<TopKLogprobRowOut> got_nt = d_out.copy_to_host();
        for (int m = 0; m < M; ++m) {
            CHECK(got_nt[m].target_id == -1);
            CHECK(got_nt[m].target_logprob == -std::numeric_limits<float>::infinity());
        }
    }
}
#endif  // NEFON_V7_PARITY_LINK_NEFON_CORE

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
    test_draft_head_16k_gpu_parity();
    test_wiener_gate_gpu_parity();
#if defined(NEFON_V7_PARITY_LINK_NEFON_CORE)
    test_dsa_w22_splitk_h32_eden_gpu_parity();
    test_dsa_w45_fast_k4_eden_gpu_parity();
    test_extract_topk_logprobs_gpu_parity();
#else
    std::printf("\n[SKIP] Groups B & C require linking nefon_core with -DNEFON_V7_PARITY_LINK_NEFON_CORE=1\n");
#endif

    std::printf("\nSUMMARY: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

#endif  // HIP
