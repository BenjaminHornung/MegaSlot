// Comprehensive EXL3 Half-Bit (1.5 / 2.5 / 3.5 bpw, K_BITS = 15 / 25 / 35, mul1) parity test.
//
// Host-only self-test (no GPU required):
//   ./test_exl3_half_bit_parity --cpu-only
//
// Full GPU parity (run on RX 7900 XTX / CUDA GPU):
//   ./test_exl3_half_bit_parity
//
// Tests:
//   1. exl3_format.hpp constexpr helpers & host half-bit packer/unpacker round-trip (vs naive bit-walker).
//   2. Tile-level bit-exactness: dq8_half_mul1_mma_a, dq8_mul1_bits_mma_a (NT=0/1), dq8_mul1_fragb
//      for K_BITS in {15, 25, 35} vs independent host dq8_half<KA, mul1> reference (0 mismatches).
//   3. Dense linear decode (M=1,4,7, NT=0/1) & prefill (M=32,64) for 1.5 / 2.5 / 3.5 bpw vs host FP64 ref.
//   4. NemoChonk-95B routed MoE via SafetensorsLoader + NemoChonkMoePool::init:
//      - Uniform 1.5 / 2.5 / 3.5 bpw, mixed (2.5, 3.0), mixed (2.0, 2.5, 3.0)
//      - Narrowed FF=3328 & full FF=4096 (L=768)
//      - M=1 decode, M=4 verify, M=7 verify, M=32 prefill super-batch
//      - NT=0 and NT=1
//      - Non-mul1 (.mcg) half-bit rejection test.
#include "exl3_format.hpp"
#include "exl3_sm86/mcg_codebook.cuh"
#include "kernel_contract.cuh"
#include "nemochonk_config.hpp"
#include "nemochonk_moe_pool.cuh"
#include "safetensors_loader.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("  [PASS] %s\n", msg);
        ++g_pass;
    } else {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_fail;
    }
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA ERROR] %s: %s\n", what, cudaGetErrorString(err));
        std::exit(2);
    }
}

uint32_t mix_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float rand_f(uint32_t idx, uint32_t salt, float scale) {
    const uint32_t x = mix_u32(idx * 2654435761u + salt * 2246822519u + 0x9e3779b9u);
    return (static_cast<float>(x & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f) * scale;
}

// Host bit-exact FP16 <-> float helpers using CUDA __half2float / __float2half_rn or IEEE conversion.
static inline float fp16_bits_to_f32_host(uint16_t h) {
    const uint32_t s = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t e = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t m = uint32_t(h) & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            uint32_t mm = m;
            int ee = -14;
            while ((mm & 0x0400u) == 0) {
                mm <<= 1;
                --ee;
            }
            mm &= 0x03FFu;
            f = s | (uint32_t(ee + 127) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static inline uint16_t f32_to_fp16_bits_host(float x) {
    const __half h = __float2half_rn(x);
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

// Bit-exact host EXL3 mul1 decode (matching ExLlamaV3 codebook.cuh and mcg_codebook.cuh):
//   sum = byte_sum(uint32_t(w) * 0x83DCD12Du) + 0x6400u   (fp16 1024..2047)
//   out = fma_fp16(sum_f16, fp16(0x1eee), fp16(0xc931))
static inline uint16_t decode_mul1_bits_host(uint16_t w) {
    const uint32_t x = static_cast<uint32_t>(w) * hf::EXL3_MUL1_CONST;
    const uint32_t bsum =
        (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    const uint16_t sum_h = static_cast<uint16_t>(hf::EXL3_MUL1_ACC + bsum);
    const float fv = fp16_bits_to_f32_host(sum_h);
    const float ki = fp16_bits_to_f32_host(0x1eeeu);
    const float kb = fp16_bits_to_f32_host(0xc931u);
    return f32_to_fp16_bits_host(std::fma(fv, ki, kb));
}

// Host half-bit packer matching upstream exl3_half_bit_upstream_spec.md:
// For a 256-weight tile at KA + 0.5 bpw (bits2 = 2*KA+1, words = 4*bits2 uint32 = 8*bits2 uint16):
//   - Even position i carries KA bits, odd position i carries KA+1 bits (MSB-first bitstream).
//   - Stored as uint32 words with SWAP16 layout so bit 31 of u32[0] is the first packed bit.
template <int KA>
std::vector<uint32_t> pack_trellis_half_host(const uint16_t raw_bits[256]) {
    constexpr int bits2 = 2 * KA + 1;
    constexpr int total_bits = 256 * bits2 / 2; // 128 * bits2
    constexpr int words = total_bits / 32;       // 4 * bits2
    std::vector<uint32_t> out(words, 0u);
    int bit_pos = 0;
    for (int i = 0; i < 256; ++i) {
        const int bw = KA + (i & 1);
        const uint32_t mask = (1u << bw) - 1u;
        const uint32_t v = static_cast<uint32_t>(raw_bits[i]) & mask;
        for (int b = bw - 1; b >= 0; --b) {
            const uint32_t bit = (v >> b) & 1u;
            const int w = bit_pos >> 5;
            const int sh = 31 - (bit_pos & 31);
            out[size_t(w)] |= (bit << sh);
            ++bit_pos;
        }
    }
    return out;
}

// Host integer-bit packer (for mixed 2.0 / 3.0 / 2.5 MoE tests).
template <int BITS>
std::vector<uint32_t> pack_trellis_int_host(const uint16_t raw_bits[256]) {
    constexpr int total_bits = 256 * BITS;
    constexpr int words = total_bits / 32;
    std::vector<uint32_t> out(words, 0u);
    int bit_pos = 0;
    const uint32_t mask = (1u << BITS) - 1u;
    for (int i = 0; i < 256; ++i) {
        const uint32_t v = static_cast<uint32_t>(raw_bits[i]) & mask;
        for (int b = BITS - 1; b >= 0; --b) {
            const uint32_t bit = (v >> b) & 1u;
            const int w = bit_pos >> 5;
            const int sh = 31 - (bit_pos & 31);
            out[size_t(w)] |= (bit << sh);
            ++bit_pos;
        }
    }
    return out;
}

// Naive MSB-first tail-biting bit-walker reference for half-bit tile (independent of dq8_half).
template <int KA>
uint16_t naive_half_state_host(const uint32_t* tile, int t) {
    constexpr int bits2 = 2 * KA + 1;
    constexpr int total_bits = 128 * bits2;
    const int end_bit = ((t >> 1) * bits2 + ((t & 1) ? bits2 : KA)) + total_bits;
    const int b_start = end_bit - 16;
    uint32_t val = 0u;
    for (int i = 0; i < 16; ++i) {
        const int p = (b_start + i) % total_bits;
        const int w = p >> 5;
        const int bit_pos = 31 - (p & 31);
        val = (val << 1) | ((tile[w] >> bit_pos) & 1u);
    }
    return static_cast<uint16_t>(val);
}

// Exact host mirror of upstream exl3_dq.cuh dq8_half<KA, mul1> (lines 289-320).
template <int KA>
void dq8_half_host_ref(const uint32_t* ptr, int lane_id, uint16_t w_out[8]) {
    constexpr int bits2 = 2 * KA + 1;
    constexpr int words = 4 * bits2;
    constexpr int gspan = 18 + 3 * KA;
    const int t_offset = lane_id << 3;
    const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;
    auto funnel_r = [](uint32_t lo, uint32_t hi, int s) -> uint32_t {
        const uint32_t sh = static_cast<uint32_t>(s) & 31u;
        return static_cast<uint32_t>(((uint64_t(hi) << 32) | uint64_t(lo)) >> sh);
    };
    {
        const int hi = (e7 - 1) >> 5;
        const int lo = (e7 - gspan) >> 5;
        const int s  = (-e7) & 31;
        const uint32_t t = funnel_r(ptr[hi % words], ptr[lo % words], s);
        w_out[7] = static_cast<uint16_t>(t & 0xFFFFu);
        w_out[6] = static_cast<uint16_t>((t >> (KA + 1)) & 0xFFFFu);
        w_out[5] = static_cast<uint16_t>((t >> (2 * KA + 1)) & 0xFFFFu);
        w_out[4] = static_cast<uint16_t>((t >> (3 * KA + 2)) & 0xFFFFu);
    }
    {
        const int hi = (e3 - 1) >> 5;
        const int lo = (e3 - gspan) >> 5;
        const int s  = (-e3) & 31;
        const uint32_t t = funnel_r(ptr[hi % words], ptr[lo % words], s);
        w_out[3] = static_cast<uint16_t>(t & 0xFFFFu);
        w_out[2] = static_cast<uint16_t>((t >> (KA + 1)) & 0xFFFFu);
        w_out[1] = static_cast<uint16_t>((t >> (2 * KA + 1)) & 0xFFFFu);
        w_out[0] = static_cast<uint16_t>((t >> (3 * KA + 2)) & 0xFFFFu);
    }
}

static inline uint16_t naive_int_state_host(const uint32_t* tile, int bits, int t) {
    const int total_bits = 256 * bits;
    const int b_start = (t + 257) * bits - 16;
    uint32_t val = 0u;
    for (int i = 0; i < 16; ++i) {
        const int p = (b_start + i) % total_bits;
        const int w = p >> 5;
        const int bit_pos = 31 - (p & 31);
        val = (val << 1) | ((tile[w] >> bit_pos) & 1u);
    }
    return static_cast<uint16_t>(val);
}

// Reconstruct raw [K, N] trellis weights W (row-major [k][n] matching Operand-A m16n8k16 layout).
// Note: in EXL3 Operand-A mapping for tile (kt, nt), lane_id (0..31) yields:
//   n0 = lane >> 2, k0 = (lane & 3) << 1
//   w0,w1 -> (n0, k0..k0+1)
//   w2,w3 -> (n0, k0+8..k0+9)
//   w4,w5 -> (n0+8, k0..k0+1)
//   w6,w7 -> (n0+8, k0+8..k0+9)
std::vector<float> decode_trellis_matrix_host(
    const uint16_t* trellis_u16, int K, int N, int k_code) {
    const int k_tiles = K / 16;
    const int n_tiles = N / 16;
    const int tile_u32 = hf::exl3_tile_u32(k_code);
    std::vector<float> W(size_t(N) * size_t(K), 0.0f); // [N, K] row-major

    for (int kt = 0; kt < k_tiles; ++kt) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis_u16) +
                                 (size_t(kt) * size_t(n_tiles) + size_t(nt)) * size_t(tile_u32);
            for (int lane = 0; lane < 32; ++lane) {
                uint16_t ws[8];
                if (k_code == 15)      dq8_half_host_ref<1>(tp, lane, ws);
                else if (k_code == 25) dq8_half_host_ref<2>(tp, lane, ws);
                else if (k_code == 35) dq8_half_host_ref<3>(tp, lane, ws);
                else {
                    for (int i = 0; i < 8; ++i) {
                        ws[i] = naive_int_state_host(tp, k_code, lane * 8 + i);
                    }
                }
                const int n0 = nt * 16 + (lane >> 2);
                const int k0 = kt * 16 + ((lane & 3) << 1);
                auto put = [&](int n, int k, uint16_t st) {
                    W[size_t(n) * size_t(K) + size_t(k)] = fp16_bits_to_f32_host(decode_mul1_bits_host(st));
                };
                put(n0,     k0,     ws[0]); put(n0,     k0 + 1, ws[1]);
                put(n0,     k0 + 8, ws[2]); put(n0,     k0 + 9, ws[3]);
                put(n0 + 8, k0,     ws[4]); put(n0 + 8, k0 + 1, ws[5]);
                put(n0 + 8, k0 + 8, ws[6]); put(n0 + 8, k0 + 9, ws[7]);
            }
        }
    }
    return W;
}

void wht128_host_inplace(float* x, int n) {
    constexpr float rscale = 0.08838834764831845f; // 1 / sqrt(128)
    for (int off = 0; off < n; off += 128) {
        float* b = x + off;
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += len * 2) {
                for (int j = 0; j < len; ++j) {
                    const float u = b[i + j];
                    const float v = b[i + j + len];
                    b[i + j]       = u + v;
                    b[i + j + len] = u - v;
                }
            }
        }
        for (int i = 0; i < 128; ++i) b[i] *= rscale;
    }
}

std::vector<float> exl3_linear_host_ref(
    const float* x, int M, int K, int N,
    const uint16_t* trellis_u16, const half* suh, const half* svh, int k_code) {
    const std::vector<float> W = decode_trellis_matrix_host(trellis_u16, K, N, k_code);
    std::vector<float> y(size_t(M) * size_t(N), 0.0f);
    std::vector<float> xr(K, 0.0f);
    std::vector<float> yr(N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            xr[k] = x[size_t(m) * K + k] * __half2float(suh[k]);
        }
        wht128_host_inplace(xr.data(), K);
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            const float* wrow = W.data() + size_t(n) * K;
            for (int k = 0; k < K; ++k) {
                acc += double(xr[k]) * double(wrow[k]);
            }
            yr[n] = static_cast<float>(acc);
        }
        wht128_host_inplace(yr.data(), N);
        for (int n = 0; n < N; ++n) {
            y[size_t(m) * N + n] = yr[n] * __half2float(svh[n]);
        }
    }
    return y;
}

float clamped_relu2_host(float v, float clamp_scale) {
    if (v <= 0.0f) return 0.0f;
    if (clamp_scale > 0.0f) {
        const float t = clamp_scale * std::tanh(v / clamp_scale);
        return t * t;
    }
    return v * v;
}

struct ErrStats {
    float max_abs = 0.0f;
    double cosine = 0.0;
};

ErrStats compute_err(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrStats s{};
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float r = ref[i];
        const float g = got[i];
        if (!std::isfinite(g)) {
            s.max_abs = INFINITY;
            s.cosine = -1.0;
            return s;
        }
        s.max_abs = std::max(s.max_abs, std::fabs(g - r));
        dot += double(r) * double(g);
        nr  += double(r) * double(r);
        ng  += double(g) * double(g);
    }
    s.cosine = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    return s;
}

std::vector<uint16_t> make_packed_matrix(int K, int N, int k_code, uint32_t salt) {
    const int k_tiles = K / 16;
    const int n_tiles = N / 16;
    const int tile_u16 = hf::exl3_tile_u16(k_code);
    std::vector<uint16_t> out(size_t(k_tiles) * size_t(n_tiles) * size_t(tile_u16), 0u);
    uint16_t raw[256];
    for (int kt = 0; kt < k_tiles; ++kt) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            for (int i = 0; i < 256; ++i) {
                raw[i] = static_cast<uint16_t>(mix_u32(
                    uint32_t((kt * n_tiles + nt) * 257 + i) + salt * 977u));
            }
            std::vector<uint32_t> packed;
            if (k_code == 15)      packed = pack_trellis_half_host<1>(raw);
            else if (k_code == 25) packed = pack_trellis_half_host<2>(raw);
            else if (k_code == 35) packed = pack_trellis_half_host<3>(raw);
            else if (k_code == 2)  packed = pack_trellis_int_host<2>(raw);
            else if (k_code == 3)  packed = pack_trellis_int_host<3>(raw);
            else                   packed = pack_trellis_int_host<4>(raw);
            std::memcpy(
                out.data() + (size_t(kt) * size_t(n_tiles) + size_t(nt)) * size_t(tile_u16),
                packed.data(),
                packed.size() * sizeof(uint32_t));
        }
    }
    return out;
}

std::vector<half> make_sign_vec(int n, uint32_t salt) {
    std::vector<half> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const float mag = 0.75f + 0.5f * std::fabs(rand_f(uint32_t(i), salt, 1.0f));
        const float sgn = (mix_u32(uint32_t(i) + salt * 131u) & 1u) ? -1.0f : 1.0f;
        v[size_t(i)] = __float2half_rn(sgn * mag);
    }
    return v;
}

void test_cpu_spec() {
    std::printf("\n[1] Host exl3_format.hpp + dq8_half<KA> spec verification\n");
    check(hf::exl3_tile_u16(15) == 24 && hf::exl3_tile_u16(25) == 40 && hf::exl3_tile_u16(35) == 56,
          "exl3_tile_u16(15/25/35) == 24/40/56");
    check(hf::exl3_tile_u32(15) == 12 && hf::exl3_tile_u32(25) == 20 && hf::exl3_tile_u32(35) == 28,
          "exl3_tile_u32(15/25/35) == 12/20/28");
    check(hf::exl3_tile_bytes(15) == 48 && hf::exl3_tile_bytes(25) == 80 && hf::exl3_tile_bytes(35) == 112,
          "exl3_tile_bytes(15/25/35) == 48/80/112");
    check(hf::exl3_code_from_tile_u16(24) == 15 &&
          hf::exl3_code_from_tile_u16(40) == 25 &&
          hf::exl3_code_from_tile_u16(56) == 35 &&
          hf::exl3_code_from_tile_u16(32) == 2 &&
          hf::exl3_code_from_tile_u16(48) == 3 &&
          hf::exl3_code_from_tile_u16(72) == 0 &&
          hf::exl3_code_from_tile_u16(112) == 0,
          "exl3_code_from_tile_u16 round-trip & invalid rejection");
    check(std::fabs(hf::exl3_bpw_from_code(15) - 1.5f) < 1e-6f &&
          std::fabs(hf::exl3_bpw_from_code(25) - 2.5f) < 1e-6f &&
          std::fabs(hf::exl3_bpw_from_code(35) - 3.5f) < 1e-6f &&
          hf::exl3_k2_from_code(15) == 3 &&
          hf::exl3_k2_from_code(25) == 5 &&
          hf::exl3_k2_from_code(35) == 7 &&
          hf::exl3_bits_mask_bit(15) == (uint64_t{1} << 15) &&
          hf::exl3_bits_mask_bit(25) == (uint64_t{1} << 25) &&
          hf::exl3_bits_mask_bit(35) == (uint64_t{1} << 35),
          "exl3_bpw / k2 / 64-bit mask helpers");

    auto verify_ka = [&](auto ka_tag, const char* label) {
        constexpr int KA = decltype(ka_tag)::value;
        int mismatches = 0;
        for (int trial = 0; trial < 32; ++trial) {
            uint16_t raw[256];
            for (int i = 0; i < 256; ++i) {
                raw[i] = static_cast<uint16_t>(mix_u32(uint32_t(trial * 257 + i + KA * 1009)));
            }
            const std::vector<uint32_t> packed = pack_trellis_half_host<KA>(raw);
            for (int lane = 0; lane < 32; ++lane) {
                uint16_t ws[8];
                dq8_half_host_ref<KA>(packed.data(), lane, ws);
                for (int j = 0; j < 8; ++j) {
                    const uint16_t ref_w = naive_half_state_host<KA>(packed.data(), lane * 8 + j);
                    if (ws[j] != ref_w) ++mismatches;
                }
            }
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "dq8_half<%d> (%s) == naive bit-walker (mismatches=%d)", KA, label, mismatches);
        check(mismatches == 0, buf);
    };
    verify_ka(std::integral_constant<int, 1>{}, "1.5 bpw");
    verify_ka(std::integral_constant<int, 2>{}, "2.5 bpw");
    verify_ka(std::integral_constant<int, 3>{}, "3.5 bpw");
}

// ============================================================================
// GPU Kernels for Tile-Level Bit-Exactness
// ============================================================================
template <int K_BITS, int KA, bool NT>
__global__ void half_bit_tile_parity_kernel(
    const uint32_t* __restrict__ tiles,
    const uint32_t* __restrict__ ref_words, // [n_tiles, 32, 4] (a0,a1,a2,a3)
    int* __restrict__ mismatches
) {
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t = static_cast<int>(blockIdx.x);
    const uint32_t* tp = tiles + static_cast<size_t>(t) * size_t(TILE_U32);
    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    const hf::DqHalfLaneMeta<KA> mh(lane);

    uint32_t a0, a1, a2, a3;
    hf::dq8_mul1_bits_mma_a<K_BITS, NT>(tp, lane, m5, m6, a0, a1, a2, a3);

    uint32_t b0, b1, b2, b3;
    hf::dq8_half_mul1_mma_a<KA, NT>(tp, mh, b0, b1, b2, b3);

    half2 f00, f01, f10, f11;
    hf::dq8_mul1_fragb<K_BITS>(tp, lane, m6, f00, f01, f10, f11);
    const uint32_t c0 = *reinterpret_cast<const uint32_t*>(&f00);
    const uint32_t c1 = *reinterpret_cast<const uint32_t*>(&f10);
    const uint32_t c2 = *reinterpret_cast<const uint32_t*>(&f01);
    const uint32_t c3 = *reinterpret_cast<const uint32_t*>(&f11);

    const uint32_t* r = ref_words + (static_cast<size_t>(t) * 32ULL + size_t(lane)) * 4ULL;
    if (a0 != r[0] || a1 != r[1] || a2 != r[2] || a3 != r[3] ||
        b0 != r[0] || b1 != r[1] || b2 != r[2] || b3 != r[3] ||
        c0 != r[0] || c1 != r[1] || c2 != r[2] || c3 != r[3]) {
        atomicAdd(mismatches, 1);
    }
}

template <int K_BITS, int KA>
void test_tile_parity_for(const char* label) {
    constexpr int N_TILES = 64;
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    std::vector<uint32_t> h_tiles(size_t(N_TILES) * size_t(TILE_U32));
    std::vector<uint32_t> h_ref(size_t(N_TILES) * 32ULL * 4ULL);
    for (int t = 0; t < N_TILES; ++t) {
        uint16_t raw[256];
        for (int i = 0; i < 256; ++i) raw[i] = static_cast<uint16_t>(mix_u32(uint32_t(t * 257 + i + K_BITS * 17)));
        const std::vector<uint32_t> p = pack_trellis_half_host<KA>(raw);
        std::memcpy(h_tiles.data() + size_t(t) * TILE_U32, p.data(), TILE_U32 * sizeof(uint32_t));
        for (int lane = 0; lane < 32; ++lane) {
            uint16_t ws[8];
            dq8_half_host_ref<KA>(p.data(), lane, ws);
            auto pack_h2 = [](uint16_t w_lo, uint16_t w_hi) -> uint32_t {
                return uint32_t(decode_mul1_bits_host(w_lo)) | (uint32_t(decode_mul1_bits_host(w_hi)) << 16);
            };
            uint32_t* r = h_ref.data() + (size_t(t) * 32ULL + size_t(lane)) * 4ULL;
            r[0] = pack_h2(ws[0], ws[1]);
            r[1] = pack_h2(ws[4], ws[5]);
            r[2] = pack_h2(ws[2], ws[3]);
            r[3] = pack_h2(ws[6], ws[7]);
        }
    }

    uint32_t* d_tiles = nullptr;
    uint32_t* d_ref = nullptr;
    int* d_mis = nullptr;
    check_cuda(cudaMalloc(&d_tiles, h_tiles.size() * sizeof(uint32_t)), "d_tiles");
    check_cuda(cudaMalloc(&d_ref, h_ref.size() * sizeof(uint32_t)), "d_ref");
    check_cuda(cudaMalloc(&d_mis, sizeof(int)), "d_mis");
    check_cuda(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "H2D tiles");
    check_cuda(cudaMemcpy(d_ref, h_ref.data(), h_ref.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "H2D ref");

    for (int nt = 0; nt <= 1; ++nt) {
        check_cuda(cudaMemset(d_mis, 0, sizeof(int)), "zero mis");
        if (nt == 0) half_bit_tile_parity_kernel<K_BITS, KA, false><<<N_TILES, 32>>>(d_tiles, d_ref, d_mis);
        else         half_bit_tile_parity_kernel<K_BITS, KA, true><<<N_TILES, 32>>>(d_tiles, d_ref, d_mis);
        check_cuda(cudaDeviceSynchronize(), "tile kernel sync");
        int h_mis = -1;
        check_cuda(cudaMemcpy(&h_mis, d_mis, sizeof(int), cudaMemcpyDeviceToHost), "D2H mis");
        char buf[128];
        std::snprintf(buf, sizeof(buf), "tile bit-exact %s NT=%d (mismatches=%d)", label, nt, h_mis);
        check(h_mis == 0, buf);
    }
    (void)cudaFree(d_tiles);
    (void)cudaFree(d_ref);
    (void)cudaFree(d_mis);
}

void test_dense_linear_parity() {
    std::printf("\n[3] Dense EXL3 linear decode (M=1,4,7 NT=0/1) & prefill (M=32,64)\n");
    constexpr int K = 512;
    constexpr int N = 512;
    constexpr size_t SCRATCH_BYTES = 64ULL << 20;
    void* d_scratch = nullptr;
    check_cuda(cudaMalloc(&d_scratch, SCRATCH_BYTES), "dense scratch");

    const int k_codes[3] = {15, 25, 35};
    const char* labels[3] = {"1.5 bpw (K=15)", "2.5 bpw (K=25)", "3.5 bpw (K=35)"};
    const int ms[5] = {1, 4, 7, 32, 64};

    for (int bi = 0; bi < 3; ++bi) {
        const int kc = k_codes[bi];
        const std::vector<uint16_t> h_tr = make_packed_matrix(K, N, kc, 100u + uint32_t(bi) * 19u);
        const std::vector<half> h_suh = make_sign_vec(K, 200u + uint32_t(bi));
        const std::vector<half> h_svh = make_sign_vec(N, 300u + uint32_t(bi));

        uint16_t* d_tr = nullptr;
        half* d_suh = nullptr;
        half* d_svh = nullptr;
        check_cuda(cudaMalloc(&d_tr, h_tr.size() * sizeof(uint16_t)), "d_tr");
        check_cuda(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)), "d_suh");
        check_cuda(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)), "d_svh");
        check_cuda(cudaMemcpy(d_tr, h_tr.data(), h_tr.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D tr");
        check_cuda(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice), "H2D suh");
        check_cuda(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice), "H2D svh");
        hf::Exl3Linear w{d_tr, d_suh, d_svh, K, N, kc};

        for (int M : ms) {
            std::vector<float> h_xf(size_t(M) * K);
            std::vector<half> h_xh(size_t(M) * K);
            for (size_t i = 0; i < h_xf.size(); ++i) {
                const half h = __float2half_rn(rand_f(uint32_t(i), uint32_t(M * 31 + kc), 0.25f));
                h_xh[i] = h;
                h_xf[i] = __half2float(h);
            }
            const std::vector<float> h_ref = exl3_linear_host_ref(
                h_xf.data(), M, K, N, h_tr.data(), h_suh.data(), h_svh.data(), kc);

            half* d_x = nullptr;
            float* d_y = nullptr;
            check_cuda(cudaMalloc(&d_x, h_xh.size() * sizeof(half)), "d_x");
            check_cuda(cudaMalloc(&d_y, h_ref.size() * sizeof(float)), "d_y");
            check_cuda(cudaMemcpy(d_x, h_xh.data(), h_xh.size() * sizeof(half), cudaMemcpyHostToDevice), "H2D x");

            const int nt_end = (M < 32) ? 1 : 0;
            for (int nt = 0; nt <= nt_end; ++nt) {
                check_cuda(cudaMemset(d_y, 0, h_ref.size() * sizeof(float)), "zero y");
                if (M < 32) {
                    hf::launch_exl3_linear(d_x, d_scratch, w, d_y, nullptr, M, nullptr, nt);
                } else {
                    hf::launch_exl3_linear_prefill(d_x, d_scratch, w, d_y, nullptr, M, nullptr, false, 0);
                }
                check_cuda(cudaDeviceSynchronize(), "dense sync");
                std::vector<float> h_got(h_ref.size());
                check_cuda(cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y");
                const ErrStats st = compute_err(h_ref, h_got);
                char buf[160];
                std::snprintf(buf, sizeof(buf), "dense %s M=%d NT=%d (max_abs=%.5f cos=%.7f)",
                              labels[bi], M, nt, st.max_abs, st.cosine);
                check(st.max_abs <= 1e-2f && st.cosine >= 0.99999, buf);
            }
            (void)cudaFree(d_x);
            (void)cudaFree(d_y);
        }
        (void)cudaFree(d_tr);
        (void)cudaFree(d_suh);
        (void)cudaFree(d_svh);
    }
    (void)cudaFree(d_scratch);
}

// Minimal safetensors file writer for end-to-end NemoChonkMoePool::init tests.
struct SimpleStWriter {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> entries;

    void add_raw(const std::string& name, const std::string& dtype,
                 std::vector<int64_t> shape, const void* ptr, size_t nbytes) {
        Entry e{name, dtype, std::move(shape), std::vector<uint8_t>(nbytes)};
        if (nbytes > 0) std::memcpy(e.bytes.data(), ptr, nbytes);
        entries.push_back(std::move(e));
    }

    void write_to(const fs::path& path) const {
        nlohmann::json hdr;
        size_t off = 0;
        for (const auto& e : entries) {
            hdr[e.name] = {
                {"dtype", e.dtype},
                {"shape", e.shape},
                {"data_offsets", {off, off + e.bytes.size()}}
            };
            off += e.bytes.size();
        }
        std::string hstr = hdr.dump();
        while ((hstr.size() & 7u) != 0u) hstr.push_back(' ');
        const uint64_t hlen = hstr.size();
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
        for (const auto& e : entries) {
            f.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        }
    }
};

void run_moe_suite(const char* name, int FF, const std::vector<int>& w1_bits, const std::vector<int>& w2_bits) {
    constexpr int L = 768;
    constexpr int E = 4;
    constexpr int K = 2;
    constexpr float CLAMP = 16.0f;

    const fs::path tmp_dir = fs::temp_directory_path() / (std::string("nefon_exl3_hb_") + name);
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    SimpleStWriter sw;
    std::vector<std::vector<uint16_t>> w1_tr(E), w2_tr(E);
    std::vector<std::vector<half>> w1_su(E), w1_sv(E), w2_su(E), w2_sv(E);
    for (int e = 0; e < E; ++e) {
        const int b1 = w1_bits[size_t(e)];
        const int b2 = w2_bits[size_t(e)];
        w1_tr[e] = make_packed_matrix(L, FF, b1, 1000u + uint32_t(e) * 13u + uint32_t(FF));
        w2_tr[e] = make_packed_matrix(FF, L, b2, 2000u + uint32_t(e) * 17u + uint32_t(FF));
        w1_su[e] = make_sign_vec(L,  3000u + uint32_t(e));
        w1_sv[e] = make_sign_vec(FF, 4000u + uint32_t(e));
        w2_su[e] = make_sign_vec(FF, 5000u + uint32_t(e));
        w2_sv[e] = make_sign_vec(L,  6000u + uint32_t(e));
        const std::string p1 = "layers.0.experts." + std::to_string(e) + ".w1";
        const std::string p2 = "layers.0.experts." + std::to_string(e) + ".w2";
        sw.add_raw(p1 + ".trellis", "I16", {L / 16, FF / 16, hf::exl3_tile_u16(b1)},
                   w1_tr[e].data(), w1_tr[e].size() * sizeof(uint16_t));
        sw.add_raw(p1 + ".suh", "F16", {L},  w1_su[e].data(), w1_su[e].size() * sizeof(half));
        sw.add_raw(p1 + ".svh", "F16", {FF}, w1_sv[e].data(), w1_sv[e].size() * sizeof(half));
        sw.add_raw(p2 + ".trellis", "I16", {FF / 16, L / 16, hf::exl3_tile_u16(b2)},
                   w2_tr[e].data(), w2_tr[e].size() * sizeof(uint16_t));
        sw.add_raw(p2 + ".suh", "F16", {FF}, w2_su[e].data(), w2_su[e].size() * sizeof(half));
        sw.add_raw(p2 + ".svh", "F16", {L},  w2_sv[e].data(), w2_sv[e].size() * sizeof(half));
    }
    sw.write_to(tmp_dir / "model-00001-of-00001.safetensors");

    hf::nemochonk::NemoChonkConfig cfg{};
    cfg.dim = L;
    cfg.moe_latent_dim = L;
    cfg.moe_expert_hidden_dim = FF;
    cfg.moe_num_experts = E;
    cfg.moe_top_k = K;
    cfg.squared_relu_tanh_clamp_scale = CLAMP;
    cfg.hybrid_layer_pattern = "ME";
    cfg.parse_hybrid_pattern();

    hf::SafetensorsLoader st;
    st.open_directory(tmp_dir.string());

    constexpr size_t POOL_BYTES = 160ULL << 20;
    void* d_pool = nullptr;
    check_cuda(cudaMalloc(&d_pool, POOL_BYTES), "moe pool vram");
    hf::nemochonk::NemoChonkMoePool pool;
    pool.init(st, cfg, d_pool, POOL_BYTES, 0, 1, false, 64);

    const int ms[4] = {1, 4, 7, 32};
    for (int M : ms) {
        std::vector<float> h_x(size_t(M) * L);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = rand_f(uint32_t(i), uint32_t(M * 17 + FF), 0.125f);
        std::vector<int32_t> h_ids(size_t(M) * K);
        std::vector<float> h_w(size_t(M) * K);
        for (int m = 0; m < M; ++m) {
            const int e0 = m % E;
            const int e1 = (m + 1) % E;
            h_ids[size_t(m) * K + 0] = e0;
            h_ids[size_t(m) * K + 1] = e1;
            h_w[size_t(m) * K + 0] = 0.65f;
            h_w[size_t(m) * K + 1] = 0.35f;
        }

        // Host reference for all M tokens.
        std::vector<float> h_ref(size_t(M) * L, 0.0f);
        for (int m = 0; m < M; ++m) {
            const float* xm = h_x.data() + size_t(m) * L;
            for (int j = 0; j < K; ++j) {
                const int e = h_ids[size_t(m) * K + j];
                const float wt = h_w[size_t(m) * K + j];
                std::vector<float> h1 = exl3_linear_host_ref(
                    xm, 1, L, FF, w1_tr[e].data(), w1_su[e].data(), w1_sv[e].data(), w1_bits[size_t(e)]);
                for (int i = 0; i < FF; ++i) h1[i] = clamped_relu2_host(h1[i], CLAMP);
                std::vector<float> y2 = exl3_linear_host_ref(
                    h1.data(), 1, FF, L, w2_tr[e].data(), w2_su[e].data(), w2_sv[e].data(), w2_bits[size_t(e)]);
                for (int i = 0; i < L; ++i) h_ref[size_t(m) * L + i] += wt * y2[i];
            }
        }

        float *d_x = nullptr, *d_y = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        check_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "moe d_x");
        check_cuda(cudaMalloc(&d_y, h_ref.size() * sizeof(float)), "moe d_y");
        check_cuda(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "moe d_ids");
        check_cuda(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "moe d_w");
        check_cuda(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
        check_cuda(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ids");
        check_cuda(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D w");

        check_cuda(cudaMemset(d_y, 0, h_ref.size() * sizeof(float)), "zero y");
        pool.forward_layer(0, d_x, d_ids, d_w, d_y, M, false, nullptr, nullptr, nullptr, nullptr, M <= 8);
        check_cuda(cudaDeviceSynchronize(), "moe sync");

        std::vector<float> h_got(h_ref.size());
        check_cuda(cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y");
        const ErrStats est = compute_err(h_ref, h_got);
        char buf[192];
        std::snprintf(buf, sizeof(buf), "MoE %s FF=%d M=%d (max_abs=%.5f cos=%.7f)",
                      name, FF, M, est.max_abs, est.cosine);
        // Scale-aware tolerance for clamped_relu2(W1 * x) squared amplification + FP16 intermediates.
        float ref_max = 1.0f;
        for (float v : h_ref) ref_max = std::max(ref_max, std::fabs(v));
        check(est.max_abs <= std::max(1e-2f, 2e-2f * ref_max) && est.cosine >= 0.9999, buf);

        (void)cudaFree(d_x);
        (void)cudaFree(d_y);
        (void)cudaFree(d_ids);
        (void)cudaFree(d_w);
    }

    pool.release();
    (void)cudaFree(d_pool);
    st.close();
    fs::remove_all(tmp_dir);
}

void test_non_mul1_rejection() {
    constexpr int L = 768, FF = 128, E = 1;
    const fs::path tmp_dir = fs::temp_directory_path() / "nefon_exl3_hb_reject_mcg";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    SimpleStWriter sw;
    std::vector<uint16_t> tr = make_packed_matrix(L, FF, 25, 1u);
    std::vector<half> su = make_sign_vec(L, 2u), sv = make_sign_vec(FF, 3u);
    uint8_t mcg_dummy = 1;
    sw.add_raw("layers.0.experts.0.w1.trellis", "I16", {L / 16, FF / 16, 40}, tr.data(), tr.size() * 2);
    sw.add_raw("layers.0.experts.0.w1.suh", "F16", {L}, su.data(), su.size() * 2);
    sw.add_raw("layers.0.experts.0.w1.svh", "F16", {FF}, sv.data(), sv.size() * 2);
    sw.add_raw("layers.0.experts.0.w1.mcg", "U8", {1}, &mcg_dummy, 1);
    sw.add_raw("layers.0.experts.0.w2.trellis", "I16", {FF / 16, L / 16, 40}, tr.data(), tr.size() * 2);
    sw.add_raw("layers.0.experts.0.w2.suh", "F16", {FF}, sv.data(), sv.size() * 2);
    sw.add_raw("layers.0.experts.0.w2.svh", "F16", {L}, su.data(), su.size() * 2);
    sw.write_to(tmp_dir / "model-00001-of-00001.safetensors");

    hf::nemochonk::NemoChonkConfig cfg{};
    cfg.dim = L; cfg.moe_latent_dim = L; cfg.moe_expert_hidden_dim = FF;
    cfg.moe_num_experts = E; cfg.moe_top_k = 1; cfg.hybrid_layer_pattern = "ME";
    cfg.parse_hybrid_pattern();

    hf::SafetensorsLoader st;
    st.open_directory(tmp_dir.string());
    void* d_pool = nullptr;
    check_cuda(cudaMalloc(&d_pool, 32ULL << 20), "reject pool");
    bool threw = false;
    try {
        hf::nemochonk::NemoChonkMoePool pool;
        pool.init(st, cfg, d_pool, 32ULL << 20, 0, 1, false, 8);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "non-mul1 (.mcg) half-bit EXL3 rejected cleanly");
    (void)cudaFree(d_pool);
    st.close();
    fs::remove_all(tmp_dir);
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }

    test_cpu_spec();
    if (cpu_only) {
        std::printf("\nSummary (cpu-only): %d passed, %d failed\n", g_pass, g_fail);
        return g_fail ? 1 : 0;
    }

    std::printf("\n[2] GPU tile-level bit-exact parity (NT=0/1, unified/direct/fragb)\n");
    test_tile_parity_for<15, 1>("1.5 bpw (K=15)");
    test_tile_parity_for<25, 2>("2.5 bpw (K=25)");
    test_tile_parity_for<35, 3>("3.5 bpw (K=35)");

    test_dense_linear_parity();

    std::printf("\n[4] NemoChonk-95B Routed MoE EXL3-v5 half-bit parity\n");
    run_moe_suite("uniform_2p5",   3328, {25, 25, 25, 25}, {25, 25, 25, 25});
    run_moe_suite("uniform_2p5",   4096, {25, 25, 25, 25}, {25, 25, 25, 25});
    run_moe_suite("uniform_1p5",   3328, {15, 15, 15, 15}, {15, 15, 15, 15});
    run_moe_suite("uniform_3p5",   3328, {35, 35, 35, 35}, {35, 35, 35, 35});
    run_moe_suite("mixed_2p5_3p0", 3328, {25, 3, 25, 3},   {3, 25, 3, 25});
    run_moe_suite("mixed_2_2p5_3", 4096, {2, 25, 3, 25},   {25, 2, 25, 3});
    test_non_mul1_rejection();

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
