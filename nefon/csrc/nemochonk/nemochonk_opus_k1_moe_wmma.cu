// ============================================================================
// Opus 5.6 Top-12 #10: K1 Fused Single-Pass EXL3-to-WMMA MoE Prefill (gfx1100)
// + Top-12 #2: W2 2^-3 / 2^6 Power-of-2 svh Overflow Protection
// ============================================================================
// Offline gfx1100 ISA compilation check (0% GPU):
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
//   hipcc --offload-arch=gfx1100 -O3 -std=c++20 -mllvm -amdgpu-enable-vopd=0
//         -Inefon/include -Inefon/csrc/exl3_sm86 -S --cuda-device-only
//         nefon/csrc/nemochonk/nemochonk_opus_k1_moe_wmma.cu
//         -o /tmp/opus_k1_moe_wmma.s
//
// Target hardware budget (gfx1100 Wave32, 0 errors, 0/0 spills):
//   - VGPR <= 192 (8 waves/SIMD)
//   - LDS  <= 32 KiB (RB=2,AG=4: 12 KiB; RB=4,AG=4: 20 KiB; RB=8,AG=2: 20 KiB)
//   - Zero global FP16 weight writeback!
//   - Centered bias-free EXL3 tile decoder: 0x6400+s then exact v_pk_add_f16(-1536)
//   - Fused W1 epilogue (FP32 h1 -> clamped_relu2 -> w2_suh -> WHT128 -> a1_hat + a1_sum)
//   - Fused W2 epilogue (direct FP32 weighted atomicAdd into y_out_f32, no +/-65504 clamp)
// ============================================================================

#include "nemochonk_opus_k1_moe_wmma.cuh"

#if !NEFON_OPUS_K1_HAS_HIP
#error "nemochonk_opus_k1_moe_wmma.cu must be compiled with hipcc (HIP device code)"
#endif

#include <hip/hip_runtime.h>
#include "exl3_format.hpp"

#include <cstdint>

namespace hf {
namespace nemochonk {
namespace opus_k1 {

// Cross-check tile geometry against repository exl3_format.hpp (mcg_codebook.cuh constants:
// EXL3_MUL1_CONST=0x83DCD12Du, ACC=0x6400u, KINV=0x1eee, KBIAS=0xc931, WHT128_RSCALE=0.08838834764831845f).
static_assert(tile_bytes_for_bits(2) == hf::exl3_tile_bytes(2), "2 bpw tile bytes mismatch");
static_assert(tile_bytes_for_bits(25) == hf::exl3_tile_bytes(25), "2.5 bpw tile bytes mismatch");
static_assert(tile_bytes_for_bits(3) == hf::exl3_tile_bytes(3), "3 bpw tile bytes mismatch");
static_assert(tile_bytes_for_bits(4) == hf::exl3_tile_bytes(4), "4 bpw tile bytes mismatch");
static_assert(tile_u32_for_bits(2) == hf::exl3_tile_u32(2), "2 bpw tile u32 mismatch");
static_assert(tile_u32_for_bits(25) == hf::exl3_tile_u32(25), "2.5 bpw tile u32 mismatch");
static_assert(tile_u32_for_bits(3) == hf::exl3_tile_u32(3), "3 bpw tile u32 mismatch");
static_assert(tile_u32_for_bits(4) == hf::exl3_tile_u32(4), "4 bpw tile u32 mismatch");

namespace {

// ----------------------------------------------------------------------------
// Wave32 gfx1100 Intrinsic Primitives (adapted from Opus 5.6 Paket #8 K1)
// ----------------------------------------------------------------------------
using k1_half = _Float16;
using k1_h2 = k1_half __attribute__((ext_vector_type(2)));
using k1_h16 = k1_half __attribute__((ext_vector_type(16)));
using k1_h8 = k1_half __attribute__((ext_vector_type(8)));
using k1_f8 = float __attribute__((ext_vector_type(8)));
using k1_f4 = float __attribute__((ext_vector_type(4)));
using k1_u4 = uint32_t __attribute__((ext_vector_type(4)));

#define K1_FN __device__ __attribute__((always_inline)) inline
#define K1_WG(n, waves) __attribute__((amdgpu_flat_work_group_size(n, n), amdgpu_waves_per_eu(waves)))
#define K1_SHARED(name, bytes) __shared__ __attribute__((aligned(16))) unsigned char name[bytes]
#define K1_UNROLL _Pragma("unroll")

#if __clang_major__ >= 20
  #define K1_FENCE(o, s) __builtin_amdgcn_fence(o, s, "local")
#else
  #define K1_FENCE(o, s) __builtin_amdgcn_fence(o, s)
#endif

K1_FN int k1_lid() { return static_cast<int>(__builtin_amdgcn_workitem_id_x()); }
K1_FN int k1_gid() { return static_cast<int>(__builtin_amdgcn_workgroup_id_x()); }

K1_FN void k1_barrier() {
    K1_FENCE(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    K1_FENCE(__ATOMIC_ACQUIRE, "workgroup");
}

K1_FN void k1_wave_lds_sync() {
    // Explicit lgkmcnt(0) matches mcg_codebook.cuh:963 and nemochonk_moe_pool.cu:3036,
    // preventing clang from reordering wave-private bt ds_load across ds_store.
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

template <class T>
K1_FN void k1_lds_st(unsigned char* p, const T& v) {
    *reinterpret_cast<T*>(p) = v;
}

template <class T>
K1_FN T k1_lds_ld(const unsigned char* p) {
    return *reinterpret_cast<const T*>(p);
}

K1_FN uint32_t k1_alignbit(uint32_t hi, uint32_t lo, uint32_t s) {
    return __builtin_amdgcn_alignbit(hi, lo, s);
}

K1_FN uint32_t k1_sad(uint32_t x, uint32_t a) {
    return __builtin_amdgcn_sad_u8(x, 0u, a);
}

K1_FN uint32_t k1_sad_hi(uint32_t x, uint32_t a) {
    return __builtin_amdgcn_sad_hi_u8(x, 0u, a);
}

// Full-rate 16-bit x 0x83DCD12D mod 2^32 using v_pk_mul_lo_u16 + v_mad_u32_u16
// (2 full-rate ops vs 1 quarter-rate v_mul_lo_u32 on RDNA3 gfx1100).
template <bool HI>
K1_FN uint32_t k1_hash(uint32_t s) {
    uint32_t r = 0u, p = 0u;
    if constexpr (HI) {
        asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r) : "v"(s), "s"(0x83DC0000u));
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(p) : "v"(s), "s"(0xD12Du), "v"(r));
    } else {
        asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(s), "s"(0x83DC0000u));
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(s), "s"(0xD12Du), "v"(r));
    }
    return p;
}

K1_FN uint32_t k1_swap_halves(uint32_t x) {
    return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, true, false);
}

K1_FN k1_f8 k1_wmma_f16(const k1_h16& a, const k1_h16& b, k1_f8 c) {
    k1_f8 res = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    asm volatile("" : "+v"(res));
    return res;
}

K1_FN float k1_fma(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
K1_FN float k1_max(float a, float b) { return __builtin_fmaxf(a, b); }
K1_FN float k1_min(float a, float b) { return __builtin_fminf(a, b); }
K1_FN void k1_sched_fence() { __builtin_amdgcn_sched_barrier(0); }
K1_FN uint32_t k1_uni(uint32_t x) { return __builtin_amdgcn_readfirstlane(x); }
K1_FN uint32_t k1_voff(uint32_t x) { asm("" : "+v"(x)); return x; }

K1_FN float k1_bits_f(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
K1_FN uint32_t k1_f_bits(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
K1_FN float k1_f16bits_to_f32(uint16_t h) {
    return static_cast<float>(__builtin_bit_cast(k1_half, h));
}
K1_FN uint16_t k1_f32_to_f16bits(float f) {
    return __builtin_bit_cast(uint16_t, static_cast<k1_half>(f));
}

K1_FN float k1_halfwave_sum(float x) {
    uint32_t u = k1_f_bits(x);
    x += k1_bits_f(__builtin_amdgcn_permlane16(u, u, 0x67452301u, 0xefcdab89u, true, false)); u = k1_f_bits(x);
    x += k1_bits_f(__builtin_amdgcn_permlane16(u, u, 0x54761032u, 0xdcfe98bau, true, false)); u = k1_f_bits(x);
    x += k1_bits_f(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, false)); u = k1_f_bits(x);
    x += k1_bits_f(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, false));
    return x;
}

K1_FN float k1_wave_sum(float x) {
    x = k1_halfwave_sum(x);
    return x + k1_bits_f(k1_swap_halves(k1_f_bits(x)));
}

K1_FN float k1_halfwave_bfly(float me, int ecol, uint32_t f0, uint32_t f1, int st) {
    const uint32_t u = k1_f_bits(me);
    const float ot = k1_bits_f(__builtin_amdgcn_permlane16(u, u, f0, f1, true, false));
    return (ecol & st) ? (ot - me) : (me + ot);
}

// In-register WHT-128 across 8 elements x 16 lanes (ecol = 0..15) inside one half-wave.
// Zero LDS, zero barriers; caller keeps all 32 lanes active across permlane16.
K1_FN void k1_wht128_halfwave_f32(float (&x)[8], int ecol) {
    K1_UNROLL for (int st = 1; st < 8; st <<= 1) {
        K1_UNROLL for (int v = 0; v < 8; ++v) {
            if (!(v & st)) {
                const float g = x[v];
                const float h = x[v + st];
                x[v] = g + h;
                x[v + st] = g - h;
            }
        }
    }
    K1_UNROLL for (int v = 0; v < 8; ++v) {
        x[v] = k1_halfwave_bfly(x[v], ecol, 0x67452301u, 0xefcdab89u, 1);
        x[v] = k1_halfwave_bfly(x[v], ecol, 0x54761032u, 0xdcfe98bau, 2);
        x[v] = k1_halfwave_bfly(x[v], ecol, 0x32107654u, 0xba98fedcu, 4);
        x[v] = k1_halfwave_bfly(x[v], ecol, 0xfedcba98u, 0x76543210u, 8);
    }
}

K1_FN void k1_wht128_warp_f32(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float s0 = v0 + v1, d0 = v0 - v1;
    const float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
    K1_UNROLL for (int stride = 1; stride < 32; stride <<= 1) {
        const float q0 = __shfl_xor(h0, stride, 32);
        const float q1 = __shfl_xor(h1, stride, 32);
        const float q2 = __shfl_xor(h2, stride, 32);
        const float q3 = __shfl_xor(h3, stride, 32);
        const uint32_t sm = (lane & stride) ? 0x80000000u : 0u;
        h0 = k1_bits_f(k1_f_bits(h0) ^ sm) + q0;
        h1 = k1_bits_f(k1_f_bits(h1) ^ sm) + q1;
        h2 = k1_bits_f(k1_f_bits(h2) ^ sm) + q2;
        h3 = k1_bits_f(k1_f_bits(h3) ^ sm) + q3;
    }
    v0 = h0 * kWht128InvSqrt;
    v1 = h1 * kWht128InvSqrt;
    v2 = h2 * kWht128InvSqrt;
    v3 = h3 * kWht128InvSqrt;
}

K1_FN float k1_clamped_relu2_hard(float x, float clamp_max) {
    if (x <= 0.0f) return 0.0f;
    const float sq = x * x;
    return (clamp_max > 0.0f && sq > clamp_max) ? clamp_max : sq;
}

K1_FN float k1_clamped_relu2_tanh(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    if (clamp_scale > 0.0f) {
        const float t = clamp_scale * tanhf(x / clamp_scale);
        return t * t;
    }
    return x * x;
}

// ----------------------------------------------------------------------------
// Bias-Free Integer-Only EXL3 Tile Decoder (8 weights/lane, 0 FP ops!)
// ----------------------------------------------------------------------------
template <int BITS>
struct K1Plan {
    static constexpr int R = num_window_regs_for_bits(BITS);
    uint32_t off[R];
    uint32_t sh[2];
};

template <int BITS>
K1_FN K1Plan<BITS> k1_plan(int lane) {
    static_assert(is_supported_bits(BITS), "K1 supports BITS in {2, 25, 3, 4}");
    K1Plan<BITS> p;
    constexpr int W = tile_u32_for_bits(BITS);
    constexpr int HB = half_bits_for_code(BITS);
    const int e = 4 * (lane + 1) * HB;
    const int hi = (e - 1) >> 5;
    const int s = (-e) & 31;
    p.off[1] = static_cast<uint32_t>(hi % W) * 4u;
    p.off[0] = static_cast<uint32_t>((hi + W - 1) % W) * 4u;
    p.sh[0] = static_cast<uint32_t>(s);
    p.sh[1] = 0u;
    if constexpr (K1Plan<BITS>::R == 3) {
        const int s1 = s + 18;
        p.sh[1] = static_cast<uint32_t>(s1 & 31);
        p.off[2] = (s1 >= 32) ? p.off[0] : p.off[1];
    }
    return p;
}

// Two 16-bit trellis windows -> centered exact FP16 pair [s0 - 512 | s1 - 512].
// (1024 + s) is exact as 0x6400 + s; subtracting exact 1536.0 (0xE600) stays exact
// in IEEE binary16 for all s in [0, 1020] and shrinks col-0 DC cancellation by 886x.
template <bool H0, bool H1>
K1_FN uint32_t k1_pair(uint32_t w0, uint32_t w1) {
    const uint32_t raw = k1_sad_hi(k1_hash<H1>(w1), k1_sad(k1_hash<H0>(w0), kExl3Mul1AccPacked));
    const k1_h2 v = __builtin_bit_cast(k1_h2, raw);
    const k1_h2 c = __builtin_bit_cast(k1_h2, kExl3CenterNegF16Packed);
    return __builtin_bit_cast(uint32_t, v + c);
}

template <int BITS>
K1_FN void k1_decode(const uint32_t* raw, const K1Plan<BITS>& pl, uint32_t* o) {
    const uint32_t u = (BITS == 4) ? raw[1] : k1_alignbit(raw[0], raw[1], pl.sh[0]);
    if constexpr (BITS == 2) {
        o[0] = k1_pair<false, false>(u >> 14, u >> 12);
        o[1] = k1_pair<false, false>(u >> 10, u >> 8);
        o[2] = k1_pair<false, false>(u >> 6, u >> 4);
        o[3] = k1_pair<false, false>(u >> 2, u);
    } else if constexpr (BITS == 4) {
        const uint32_t v = k1_alignbit(raw[0], u, 20u);
        o[0] = k1_pair<false, false>(v >> 8, v >> 4);
        o[1] = k1_pair<false, true>(v, u);
        o[2] = k1_pair<false, false>(u >> 12, u >> 8);
        o[3] = k1_pair<false, false>(u >> 4, u);
    } else {
        const uint32_t v = k1_alignbit(raw[0], raw[2], pl.sh[1]);
        if constexpr (BITS == 25) {
            o[0] = k1_pair<false, false>(v, u >> 15);
            o[1] = k1_pair<false, false>(u >> 13, u >> 10);
            o[2] = k1_pair<false, false>(u >> 8, u >> 5);
            o[3] = k1_pair<false, false>(u >> 3, u);
        } else { // BITS == 3
            o[0] = k1_pair<false, false>(v >> 3, v);
            o[1] = k1_pair<false, false>(u >> 15, u >> 12);
            o[2] = k1_pair<false, false>(u >> 9, u >> 6);
            o[3] = k1_pair<false, false>(u >> 3, u);
        }
    }
}

// ============================================================================
// K1 Main Kernel: Single-Pass EXL3 -> WMMA (0 B global FP16 weight writeback)
// ============================================================================
// Computes Y[rows][128] = svh_scale * svh[128] * WHT128(X_hat[rows][K] * W_hat[K][128]) / sqrt(128).
// Each WG (256 threads, 8 waves) owns one 128-column WHT slice and up to 16 * RB rows.
// Wave w owns 16 output columns (n16 = w) and RB row blocks (BM = 16 * RB).
enum class K1EpiMode : int {
    WriteF16Sat   = 0, // Standalone proj API: clamped FP16 output
    WriteF16Unsat = 1, // Standalone proj API: unclamped FP16 output
    W1ActHardF16  = 2, // Fused W1: FP32 h1 -> hard clamped_relu2 -> w2_suh -> WHT128 -> FP16 a1_hat + atomicAdd a1_sum
    W1ActTanhF16  = 3, // Fused W1: FP32 h1 -> tanh clamped_relu2 -> w2_suh -> WHT128 -> FP16 a1_hat + atomicAdd a1_sum
    W2AddF32      = 4, // Fused W2: direct FP32 weighted atomicAdd(&y_out_f32[tok * ldy + col], wt * z)
    W2StoreF32    = 5, // Fused W2 (non-atomic): direct FP32 coalesced store y_partials[pair * ldy + col] = wt * z
};

template <int BITS, int RB, int AG, K1EpiMode EPI_MODE>
__global__ K1_WG(256, 8)
void opus_k1_moe_exl3_wmma_kernel(
    const OpusK1Job* __restrict__ jobs,
    const uint32_t* __restrict__ job_count_ptr, // Optional GPU count (nullptr => use max_jobs)
    uint32_t max_jobs,
    const k1_half* __restrict__ X,
    uint32_t ldx,
    const float* __restrict__ xsum,
    k1_half* __restrict__ Y,
    uint32_t ldy,
    float svh_scale,
    float act_clamp_param,
    float* __restrict__ out_aux_f32,          // W1: a1_sum_f32 [P]; W2: y_out_f32 [M, L]
    const int32_t* __restrict__ tok_idx_ptr,  // W2 only: [P]
    const float* __restrict__ tok_w_ptr)      // W2 only: [P]
{
    const uint32_t gid = static_cast<uint32_t>(k1_gid());
    const uint32_t n_jobs = job_count_ptr ? *job_count_ptr : max_jobs;
    if (gid >= n_jobs) return;

    const OpusK1Job job = jobs[gid];
    constexpr bool IS_W1_ACT = (EPI_MODE == K1EpiMode::W1ActHardF16 ||
                                EPI_MODE == K1EpiMode::W1ActTanhF16);
    if (job.rows == 0u || job.k_chunks == 0u || job.n_tiles == 0u || !job.w_ptr || !job.svh_ptr ||
        (IS_W1_ACT && !job.w2_suh_ptr)) {
        return;
    }

    constexpr uint32_t LDS_BYTES = 8u * 512u + 2u * RB * 16u * AG * 32u;
    static_assert(LDS_BYTES <= kMaxLdsBytes, "K1 LDS must stay <= 32 KiB");
    static_assert((AG == 2 || AG == 4), "AG must be 2 or 4");
    K1_SHARED(lds, LDS_BYTES);

    using Plan = K1Plan<BITS>;
    constexpr int R = Plan::R;
    constexpr int ROWS = 16 * RB;
    constexpr int TB = tile_bytes_for_bits(BITS);
    constexpr int A_STRIDE = AG * 32; // Bytes per row per chunk (64 for AG=2, 128 for AG=4)
    constexpr int A_BUF = ROWS * A_STRIDE;
    constexpr int AV = A_BUF / (256 * 16); // uint4 loads per thread per chunk
    constexpr int C16_MASK = (2 * AG) - 1;
    constexpr int U4_PER_ROW = A_STRIDE / 16; // 4 for AG=2, 8 for AG=4
    constexpr int U4_SHIFT = (AG == 2) ? 2 : 3;
    static_assert(A_BUF == AV * 256 * 16, "A_BUF must divide evenly across 256 threads x 16 B");

    const int lid = k1_lid();
    const int lane = lid & 31;
    const int wave = lid >> 5;
    const int lrow = lane & 15;
    const int hi16 = lane >> 4;
    unsigned char* bt = lds + wave * 512; // wave-private B tile [16 cols n][16 k] FP16
    unsigned char* sa = lds + 8 * 512;

    const Plan pl = k1_plan<BITS>(lane);
    const uint8_t* wb = job.w_ptr + k1_uni(static_cast<uint32_t>(wave)) * TB;
    const uint32_t w_step = job.n_tiles * TB;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(
        X + static_cast<uint64_t>(job.x_row0) * ldx);

    auto a_addr = [&](int buf, int row, int c16) {
        return sa + buf * A_BUF + row * A_STRIDE + ((c16 ^ ((row >> 1) & C16_MASK)) << 4);
    };
    auto b_addr = [&](int n, int half16) {
        return bt + n * 32 + ((half16 ^ ((n >> 2) & 1)) << 4);
    };

    k1_f8 acc[RB];
    K1_UNROLL for (int r = 0; r < RB; ++r) {
        K1_UNROLL for (int v = 0; v < 8; ++v) acc[r][v] = 0.0f;
    }

    uint32_t raw0[AG][R];
    uint32_t raw1[AG][R];
    k1_u4 areg[AV];
    uint32_t aoff[AV];
    K1_UNROLL for (int i = 0; i < AV; ++i) {
        const uint32_t e = static_cast<uint32_t>(lid + i * 256);
        const uint32_t r = e >> U4_SHIFT;
        aoff[i] = ((r < job.rows) ? r : (job.rows - 1u)) * ldx * 2u +
                  (e & static_cast<uint32_t>(U4_PER_ROW - 1)) * 16u;
    }

    auto fetch = [&](int chunk, uint32_t (&raw)[AG][R]) {
        const uint8_t* xc = xb + static_cast<uint32_t>(chunk) * static_cast<uint32_t>(A_STRIDE);
        K1_UNROLL for (int i = 0; i < AV; ++i) {
            areg[i] = *reinterpret_cast<const k1_u4*>(xc + k1_voff(aoff[i]));
        }
        K1_UNROLL for (int j = 0; j < AG; ++j) {
            const uint8_t* t = wb + static_cast<uint32_t>(chunk * AG + j) * w_step;
            K1_UNROLL for (int i = 0; i < R; ++i) {
                raw[j][i] = *reinterpret_cast<const uint32_t*>(t + k1_voff(pl.off[i]));
            }
        }
    };
    auto stage_a = [&](int buf) {
        K1_UNROLL for (int i = 0; i < AV; ++i) {
            const int e = lid + i * 256;
            k1_lds_st(a_addr(buf, e >> U4_SHIFT, e & (U4_PER_ROW - 1)), areg[i]);
        }
    };

    const int C = static_cast<int>(job.k_chunks);
    const int c0 = lane >> 2;
    const int k0 = (lane & 3) * 4;

    auto chunk_step = [&](int c, int s, uint32_t (&now)[AG][R], uint32_t (&next)[AG][R]) {
        if (c + 1 < C) fetch(c + 1, next);
        K1_UNROLL for (int j = 0; j < AG; ++j) {
            uint32_t o[4];
            k1_decode<BITS>(now[j], pl, o);
            k1_lds_st(b_addr(c0, 0) + k0, o[0]);
            k1_lds_st(b_addr(c0, 1) + k0, o[1]);
            k1_lds_st(b_addr(c0 + 8, 0) + k0, o[2]);
            k1_lds_st(b_addr(c0 + 8, 1) + k0, o[3]);
            k1_wave_lds_sync();
            k1_h16 fb;
            {
                const k1_h8 lo = k1_lds_ld<k1_h8>(b_addr(lrow, 0));
                const k1_h8 hi = k1_lds_ld<k1_h8>(b_addr(lrow, 1));
                K1_UNROLL for (int q = 0; q < 8; ++q) {
                    fb[q] = lo[q];
                    fb[q + 8] = hi[q];
                }
            }
            k1_wave_lds_sync();
            K1_UNROLL for (int r = 0; r < RB; ++r) {
                k1_h16 fa;
                const int row = r * 16 + lrow;
                const k1_h8 lo = k1_lds_ld<k1_h8>(a_addr(s, row, 2 * j));
                const k1_h8 hi = k1_lds_ld<k1_h8>(a_addr(s, row, 2 * j + 1));
                K1_UNROLL for (int q = 0; q < 8; ++q) {
                    fa[q] = lo[q];
                    fa[q + 8] = hi[q];
                }
                acc[r] = k1_wmma_f16(fb, fa, acc[r]);
                if (r & 1) k1_sched_fence();
            }
            k1_sched_fence();
        }
        if (c + 1 < C) stage_a(s ^ 1);
        k1_barrier();
    };

    fetch(0, raw0);
    stage_a(0);
    k1_barrier();
    for (int c = 0; c < C; c += 2) {
        chunk_step(c, 0, raw0, raw1);
        if (c + 1 < C) chunk_step(c + 1, 1, raw1, raw0);
    }

    // Epilogue: WHT-128 = H8 (across waves) x H16 (in-wave), then column-0 bias compensation
    // and K_INV * INV_SQRT128 * svh_scale folded into svh in FP32 (0 ULP power-of-2 shift!).
    K1_UNROLL for (int r = 0; r < RB; ++r) {
        K1_UNROLL for (int st = 1; st < 8; st <<= 1) {
            K1_UNROLL for (int v = 0; v < 8; ++v) {
                if (!(v & st)) {
                    const float a = acc[r][v];
                    const float b = acc[r][v + st];
                    acc[r][v] = a + b;
                    acc[r][v + st] = a - b;
                }
            }
        }
        K1_UNROLL for (int v = 0; v < 8; ++v) {
            const float me = acc[r][v];
            const float ot = k1_bits_f(k1_swap_halves(k1_f_bits(me)));
            acc[r][v] = hi16 ? (ot - me) : (me + ot);
        }
    }

    const int erow = lid >> 4;
    const int ecol = lid & 15;
    const float sc_common = kExl3Mul1KInv * kWht128InvSqrt * svh_scale;
    float sv[8];
    K1_UNROLL for (int j = 0; j < 8; ++j) {
        sv[j] = k1_f16bits_to_f32(job.svh_ptr[j * 16 + ecol]) * sc_common;
    }

    constexpr int EPI = (RB >= 4) ? 2 : 1;
    static_assert(static_cast<uint32_t>(EPI * 8192) <= LDS_BYTES, "epilogue scratch must fit in LDS");
    K1_UNROLL for (int r0 = 0; r0 < RB; r0 += EPI) {
        K1_UNROLL for (int e = 0; e < EPI && r0 + e < RB; ++e) {
            K1_UNROLL for (int v = 0; v < 8; ++v) {
                k1_lds_st(lds + e * 8192 + lrow * 512 + (2 * v + hi16) * 32 + wave * 4,
                          acc[r0 + e][v]);
            }
        }
        k1_barrier();
        K1_UNROLL for (int e = 0; e < EPI && r0 + e < RB; ++e) {
            const unsigned char* p = lds + e * 8192 + erow * 512 + ecol * 32;
            const k1_f4 a = k1_lds_ld<k1_f4>(p);
            const k1_f4 b = k1_lds_ld<k1_f4>(p + 16);
            float x[8] = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
            K1_UNROLL for (int st = 1; st < 8; st <<= 1) {
                K1_UNROLL for (int v = 0; v < 8; ++v) {
                    if (!(v & st)) {
                        const float g = x[v];
                        const float h = x[v + st];
                        x[v] = g + h;
                        x[v + st] = g - h;
                    }
                }
            }
            const uint32_t row = static_cast<uint32_t>((r0 + e) * 16 + erow);
            const bool row_ok = (row < job.rows);
            if constexpr (EPI_MODE == K1EpiMode::W1ActHardF16 || EPI_MODE == K1EpiMode::W1ActTanhF16) {
                if (row_ok && ecol == 0) {
                    x[0] = k1_fma(xsum[job.x_row0 + row], kExl3CenteredBiasDcCoeff, x[0]);
                }
                K1_UNROLL for (int j = 0; j < 8; ++j) {
                    const float h1 = x[j] * sv[j];
                    const float act = (EPI_MODE == K1EpiMode::W1ActHardF16)
                                          ? k1_clamped_relu2_hard(h1, act_clamp_param)
                                          : k1_clamped_relu2_tanh(h1, act_clamp_param);
                    x[j] = act * k1_f16bits_to_f32(job.w2_suh_ptr[j * 16 + ecol]);
                }
                // Second WHT-128 fully in registers (0 LDS, 0 barriers; all 32 lanes active!)
                k1_wht128_halfwave_f32(x, ecol);
                float slice_sum = 0.0f;
                k1_half* y = Y + static_cast<uint64_t>(job.y_row0 + row) * ldy + job.y_col0 + ecol;
                K1_UNROLL for (int j = 0; j < 8; ++j) {
                    float z = x[j] * kWht128InvSqrt;
                    z = k1_min(k1_max(z, -kF16MaxFinite), kF16MaxFinite);
                    const uint16_t hb = k1_f32_to_f16bits(z);
                    if (row_ok) y[j * 16] = __builtin_bit_cast(k1_half, hb);
                    slice_sum += k1_f16bits_to_f32(hb);
                }
                slice_sum = k1_halfwave_sum(slice_sum);
                if (row_ok && ecol == 0) {
                    atomicAdd(&out_aux_f32[job.y_row0 + row], slice_sum);
                }
            } else if constexpr (EPI_MODE == K1EpiMode::W2AddF32) {
                if (row_ok) {
                    if (ecol == 0) {
                        x[0] = k1_fma(xsum[job.x_row0 + row], kExl3CenteredBiasDcCoeff, x[0]);
                    }
                    const uint32_t pair = job.y_row0 + row;
                    const int32_t tok = tok_idx_ptr[pair];
                    const float wt = tok_w_ptr[pair];
                    float* y = out_aux_f32 + static_cast<uint64_t>(tok) * ldy + job.y_col0 + ecol;
                    K1_UNROLL for (int j = 0; j < 8; ++j) {
                        atomicAdd(&y[j * 16], wt * (x[j] * sv[j]));
                    }
                }
            } else if constexpr (EPI_MODE == K1EpiMode::W2StoreF32) {
                if (row_ok) {
                    if (ecol == 0) {
                        x[0] = k1_fma(xsum[job.x_row0 + row], kExl3CenteredBiasDcCoeff, x[0]);
                    }
                    const uint32_t pair = job.y_row0 + row;
                    const float wt = tok_w_ptr[pair];
                    float* y = out_aux_f32 + static_cast<uint64_t>(pair) * ldy + job.y_col0 + ecol;
                    K1_UNROLL for (int j = 0; j < 8; ++j) {
                        y[j * 16] = wt * (x[j] * sv[j]);
                    }
                }
            } else {
                if (row_ok) {
                    if (ecol == 0) {
                        x[0] = k1_fma(xsum[job.x_row0 + row], kExl3CenteredBiasDcCoeff, x[0]);
                    }
                    k1_half* y = Y + static_cast<uint64_t>(job.y_row0 + row) * ldy + job.y_col0 + ecol;
                    K1_UNROLL for (int j = 0; j < 8; ++j) {
                        float z = x[j] * sv[j];
                        if constexpr (EPI_MODE == K1EpiMode::WriteF16Sat) {
                            z = k1_min(k1_max(z, -kF16MaxFinite), kF16MaxFinite);
                        }
                        y[j * 16] = static_cast<k1_half>(z);
                    }
                }
            }
        }
        k1_barrier();
    }
}

// ----------------------------------------------------------------------------
// Zero-Sync GPU Routing / Job-Builder / WHT / Scatter Support Kernels
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256)
void opus_k1_count_experts_kernel(
    const int32_t* __restrict__ topk_ids,
    uint32_t total_pairs,
    int num_experts,
    uint32_t* __restrict__ counts)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_pairs) return;
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) {
        atomicAdd(&counts[e], 1u);
    }
}

// Parallel 256-thread deterministic prefix-sum + per-bit-bucket OpusK1Job emission for both W1 and W2.
// Handles arbitrary num_experts in 256-expert tiles using a 9-channel warp/block exclusive scan
// (zero atomics, exact same job order as serial reference, ~100x faster at E=352, M=4096!).
__global__ __launch_bounds__(256)
void opus_k1_build_jobs_kernel(
    const uint32_t* __restrict__ counts,
    uint32_t* __restrict__ offsets,
    uint32_t* __restrict__ cursors,
    const OpusK1ExpertDev* __restrict__ experts,
    int num_experts,
    int L, int FF, int rb,
    uint32_t max_w1_jobs,
    uint32_t max_w2_jobs,
    uint32_t* __restrict__ w1_job_cnt,
    uint32_t* __restrict__ w2_job_cnt,
    OpusK1Job* __restrict__ w1_jobs,
    OpusK1Job* __restrict__ w2_jobs)
{
    __shared__ uint32_t s_warp[8][9];
    __shared__ uint32_t s_run[9];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint32_t bm = static_cast<uint32_t>(rb * 16);
    const uint32_t ag = static_cast<uint32_t>(ag_for_rb(rb));
    const uint32_t w1_slices = static_cast<uint32_t>(FF) / kWhtBlock;
    const uint32_t w2_slices = static_cast<uint32_t>(L) / kWhtBlock;
    const uint32_t w1_nt = static_cast<uint32_t>(FF) / 16u;
    const uint32_t w2_nt = static_cast<uint32_t>(L) / 16u;
    const uint32_t w1_kc = static_cast<uint32_t>(L) / (16u * ag);
    const uint32_t w2_kc = static_cast<uint32_t>(FF) / (16u * ag);

    if (tid < 9) s_run[tid] = 0u;
    k1_barrier();

    for (int e_base = 0; e_base < num_experts; e_base += 256) {
        const int e = e_base + tid;
        uint32_t cnt = 0u;
        uint32_t rb_cnt = 0u;
        int b1 = -1;
        int b2 = -1;
        OpusK1ExpertDev ex{};
        uint32_t vals[9] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

        if (e < num_experts) {
            cnt = counts[e];
            vals[0] = cnt;
            if (cnt > 0u) {
                ex = experts[e];
                const bool valid = ex.w1_trellis && ex.w1_suh && ex.w1_svh &&
                                   ex.w2_trellis && ex.w2_suh && ex.w2_svh;
                if (valid) {
                    b1 = bit_bucket_index(ex.w1_bits);
                    b2 = bit_bucket_index(ex.w2_bits);
                    if (b1 >= 0 && b2 >= 0) {
                        rb_cnt = (cnt + bm - 1u) / bm;
                        vals[1 + b1] = rb_cnt;
                        vals[5 + b2] = rb_cnt;
                    }
                }
            }
        }

        uint32_t scan[9];
        K1_UNROLL for (int i = 0; i < 9; ++i) {
            uint32_t v = vals[i];
            K1_UNROLL for (int off = 1; off < 32; off <<= 1) {
                const uint32_t n = __shfl_up(v, off, 32);
                if (lane >= off) v += n;
            }
            scan[i] = v;
        }
        if (lane == 31) {
            K1_UNROLL for (int i = 0; i < 9; ++i) s_warp[warp][i] = scan[i];
        }
        k1_barrier();

        if (tid < 9) {
            uint32_t acc = s_run[tid];
            K1_UNROLL for (int w = 0; w < 8; ++w) {
                const uint32_t tmp = s_warp[w][tid];
                s_warp[w][tid] = acc;
                acc += tmp;
            }
            s_run[tid] = acc;
        }
        k1_barrier();

        if (e < num_experts) {
            const uint32_t cur = s_warp[warp][0] + (scan[0] - vals[0]);
            offsets[e] = cur;
            cursors[e] = cur;
            if (rb_cnt > 0u && b1 >= 0 && b2 >= 0) {
                const uint32_t tb1 = static_cast<uint32_t>(tile_bytes_for_bits(ex.w1_bits));
                const uint32_t tb2 = static_cast<uint32_t>(tile_bytes_for_bits(ex.w2_bits));
                const uint8_t* w1_base = reinterpret_cast<const uint8_t*>(ex.w1_trellis);
                const uint8_t* w2_base = reinterpret_cast<const uint8_t*>(ex.w2_trellis);
                uint32_t idx1 = (s_warp[warp][1 + b1] + (scan[1 + b1] - vals[1 + b1])) * w1_slices;
                uint32_t idx2 = (s_warp[warp][5 + b2] + (scan[5 + b2] - vals[5 + b2])) * w2_slices;
                OpusK1Job* out1 = w1_jobs + static_cast<size_t>(b1) * max_w1_jobs;
                OpusK1Job* out2 = w2_jobs + static_cast<size_t>(b2) * max_w2_jobs;
                for (uint32_t r0 = 0u; r0 < cnt; r0 += bm) {
                    const uint32_t rows = (cnt - r0 < bm) ? (cnt - r0) : bm;
                    for (uint32_t s = 0u; s < w1_slices; ++s) {
                        if (idx1 < max_w1_jobs) {
                            OpusK1Job j{};
                            j.w_ptr = w1_base + (s * 8u) * tb1;
                            j.svh_ptr = ex.w1_svh + s * kWhtBlock;
                            j.x_row0 = cur + r0;
                            j.y_row0 = cur + r0;
                            j.y_col0 = s * kWhtBlock;
                            j.rows = rows;
                            j.n_tiles = w1_nt;
                            j.k_chunks = w1_kc;
                            j.w2_suh_ptr = ex.w2_suh + s * kWhtBlock;
                            out1[idx1] = j;
                        }
                        ++idx1;
                    }
                    for (uint32_t s = 0u; s < w2_slices; ++s) {
                        if (idx2 < max_w2_jobs) {
                            OpusK1Job j{};
                            j.w_ptr = w2_base + (s * 8u) * tb2;
                            j.svh_ptr = ex.w2_svh + s * kWhtBlock;
                            j.x_row0 = cur + r0;
                            j.y_row0 = cur + r0;
                            j.y_col0 = s * kWhtBlock;
                            j.rows = rows;
                            j.n_tiles = w2_nt;
                            j.k_chunks = w2_kc;
                            out2[idx2] = j;
                        }
                        ++idx2;
                    }
                }
            }
        }
        k1_barrier();
    }

    if (tid < kNumBitBuckets) {
        w1_job_cnt[tid] = s_run[1 + tid] * w1_slices;
        w2_job_cnt[tid] = s_run[5 + tid] * w2_slices;
    }
}

__global__ __launch_bounds__(256)
void opus_k1_scatter_pairs_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const OpusK1ExpertDev* __restrict__ experts,
    uint32_t total_pairs,
    int top_k, int num_experts,
    uint32_t* __restrict__ cursors,
    int32_t* __restrict__ tok_idx,
    int32_t* __restrict__ exp_idx,
    float* __restrict__ tok_w,
    int32_t* __restrict__ pair_to_slot)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_pairs) return;
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) {
        const uint32_t pos = atomicAdd(&cursors[e], 1u);
        tok_idx[pos] = static_cast<int32_t>(i / static_cast<uint32_t>(top_k));
        exp_idx[pos] = e;
        tok_w[pos] = topk_w[i];
        if (pair_to_slot) {
            const OpusK1ExpertDev ex = experts[e];
            const bool valid = ex.w1_trellis && ex.w1_suh && ex.w1_svh &&
                               ex.w2_trellis && ex.w2_suh && ex.w2_svh &&
                               bit_bucket_index(ex.w1_bits) >= 0 &&
                               bit_bucket_index(ex.w2_bits) >= 0;
            pair_to_slot[i] = valid ? static_cast<int32_t>(pos) : -1;
        }
    } else if (pair_to_slot) {
        pair_to_slot[i] = -1;
    }
}

// Deterministic non-atomic FP32 reduce over y_partials[slot, L] -> y_out_f32[tok, L].
// 1 wave32 per (128-col slice, token), 8 tokens per 256-thread block, coalesced float4 I/O!
__global__ __launch_bounds__(256)
void opus_k1_reduce_y_partials_kernel(
    const float* __restrict__ y_partials,
    const int32_t* __restrict__ pair_to_slot,
    float* __restrict__ y_out_f32,
    int M, int L, int top_k,
    bool add_to_y)
{
    const int nb = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y) * 8 + static_cast<int>(threadIdx.x >> 5);
    if (tok >= M) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int col = (nb << 7) + (lane << 2);
    const int p_base = tok * top_k;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int32_t slot = pair_to_slot[p_base + k];
        if (slot >= 0) {
            const float4 f = *reinterpret_cast<const float4*>(
                y_partials + static_cast<size_t>(slot) * static_cast<size_t>(L) + col);
            s0 += f.x;
            s1 += f.y;
            s2 += f.z;
            s3 += f.w;
        }
    }
    float* dst = y_out_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col;
    if (add_to_y) {
        const float4 prev = *reinterpret_cast<const float4*>(dst);
        *reinterpret_cast<float4*>(dst) = make_float4(prev.x + s0, prev.y + s1, prev.z + s2, prev.w + s3);
    } else {
        *reinterpret_cast<float4*>(dst) = make_float4(s0, s1, s2, s3);
    }
}

// 1 wave = 1 pair row; loops over K/128 blocks to compute suh * x -> WHT128 / sqrt(128) -> FP16 x_hat
// and exact FP32 x_sum over the stored FP16 values (zero atomics, deterministic order!).
__global__ __launch_bounds__(256)
void opus_k1_prep_x_wht_xsum_kernel(
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ exp_idx,
    const OpusK1ExpertDev* __restrict__ experts,
    uint32_t total_pairs,
    int L,
    uint16_t* __restrict__ x_hat_f16,
    float* __restrict__ x_sum_f32)
{
    const uint32_t wave_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wave_global >= total_pairs) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int e = exp_idx[wave_global];
    const uint16_t* suh = experts[e].w1_suh;
    if (!suh) {
        if (lane == 0) x_sum_f32[wave_global] = 0.0f;
        return;
    }
    const int tok = tok_idx[wave_global];
    const float* x_row = x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L);
    uint16_t* out_row = x_hat_f16 + static_cast<size_t>(wave_global) * static_cast<size_t>(L);
    float sum = 0.0f;
    for (int g = 0; g < L; g += 128) {
        const int col = g + (lane << 2);
        const float4 xf = *reinterpret_cast<const float4*>(x_row + col);
        const uint2 sv = *reinterpret_cast<const uint2*>(suh + col);
        const uint16_t s0 = static_cast<uint16_t>(sv.x & 0xFFFFu);
        const uint16_t s1 = static_cast<uint16_t>(sv.x >> 16);
        const uint16_t s2 = static_cast<uint16_t>(sv.y & 0xFFFFu);
        const uint16_t s3 = static_cast<uint16_t>(sv.y >> 16);
        float v0 = xf.x * k1_f16bits_to_f32(s0);
        float v1 = xf.y * k1_f16bits_to_f32(s1);
        float v2 = xf.z * k1_f16bits_to_f32(s2);
        float v3 = xf.w * k1_f16bits_to_f32(s3);
        k1_wht128_warp_f32(v0, v1, v2, v3, lane);
        const uint16_t h0 = k1_f32_to_f16bits(v0);
        const uint16_t h1 = k1_f32_to_f16bits(v1);
        const uint16_t h2 = k1_f32_to_f16bits(v2);
        const uint16_t h3 = k1_f32_to_f16bits(v3);
        uint2 ov;
        ov.x = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        ov.y = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
        *reinterpret_cast<uint2*>(out_row + col) = ov;
        sum += k1_f16bits_to_f32(h0) + k1_f16bits_to_f32(h1) +
               k1_f16bits_to_f32(h2) + k1_f16bits_to_f32(h3);
    }
    sum = k1_wave_sum(sum);
    if (lane == 0) x_sum_f32[wave_global] = sum;
}

template <int BITS, int RB, K1EpiMode EPI_MODE>
void launch_k1_kernel_impl(
    const OpusK1Job* jobs,
    const uint32_t* job_cnt_ptr,
    uint32_t max_jobs,
    const k1_half* x_hat,
    uint32_t ldx,
    const float* x_sum,
    k1_half* y_out,
    uint32_t ldy,
    float svh_scale,
    float act_clamp_param,
    float* out_aux_f32,
    const int32_t* tok_idx_ptr,
    const float* tok_w_ptr,
    hipStream_t stream)
{
    if (max_jobs == 0u) return;
    constexpr int AG = ag_for_rb(RB);
    opus_k1_moe_exl3_wmma_kernel<BITS, RB, AG, EPI_MODE><<<dim3(max_jobs), dim3(256), 0, stream>>>(
        jobs, job_cnt_ptr, max_jobs, x_hat, ldx, x_sum, y_out, ldy, svh_scale,
        act_clamp_param, out_aux_f32, tok_idx_ptr, tok_w_ptr);
}

int dispatch_k1_bits_rb(
    int bits, int rb, K1EpiMode epi_mode,
    const OpusK1Job* jobs,
    const uint32_t* job_cnt_ptr,
    uint32_t max_jobs,
    const k1_half* x_hat,
    uint32_t ldx,
    const float* x_sum,
    k1_half* y_out,
    uint32_t ldy,
    float svh_scale,
    float act_clamp_param,
    float* out_aux_f32,
    const int32_t* tok_idx_ptr,
    const float* tok_w_ptr,
    hipStream_t stream)
{
    if (max_jobs == 0u) return 0;
    auto go_epi = [&]<int B, int R>() {
        switch (epi_mode) {
            case K1EpiMode::WriteF16Sat:
                launch_k1_kernel_impl<B, R, K1EpiMode::WriteF16Sat>(jobs, job_cnt_ptr, max_jobs, x_hat, ldx, x_sum, y_out, ldy, svh_scale, act_clamp_param, out_aux_f32, tok_idx_ptr, tok_w_ptr, stream);
                break;
            case K1EpiMode::WriteF16Unsat:
                launch_k1_kernel_impl<B, R, K1EpiMode::WriteF16Unsat>(jobs, job_cnt_ptr, max_jobs, x_hat, ldx, x_sum, y_out, ldy, svh_scale, act_clamp_param, out_aux_f32, tok_idx_ptr, tok_w_ptr, stream);
                break;
            case K1EpiMode::W1ActHardF16:
                launch_k1_kernel_impl<B, R, K1EpiMode::W1ActHardF16>(jobs, job_cnt_ptr, max_jobs, x_hat, ldx, x_sum, y_out, ldy, svh_scale, act_clamp_param, out_aux_f32, tok_idx_ptr, tok_w_ptr, stream);
                break;
            case K1EpiMode::W1ActTanhF16:
                launch_k1_kernel_impl<B, R, K1EpiMode::W1ActTanhF16>(jobs, job_cnt_ptr, max_jobs, x_hat, ldx, x_sum, y_out, ldy, svh_scale, act_clamp_param, out_aux_f32, tok_idx_ptr, tok_w_ptr, stream);
                break;
            case K1EpiMode::W2AddF32:
                launch_k1_kernel_impl<B, R, K1EpiMode::W2AddF32>(jobs, job_cnt_ptr, max_jobs, x_hat, ldx, x_sum, y_out, ldy, svh_scale, act_clamp_param, out_aux_f32, tok_idx_ptr, tok_w_ptr, stream);
                break;
            case K1EpiMode::W2StoreF32:
                launch_k1_kernel_impl<B, R, K1EpiMode::W2StoreF32>(jobs, job_cnt_ptr, max_jobs, x_hat, ldx, x_sum, y_out, ldy, svh_scale, act_clamp_param, out_aux_f32, tok_idx_ptr, tok_w_ptr, stream);
                break;
        }
    };
    auto go_rb = [&]<int B>() {
        if (rb == 2)      go_epi.template operator()<B, 2>();
        else if (rb == 4) go_epi.template operator()<B, 4>();
        else if (rb == 8) go_epi.template operator()<B, 8>();
    };
    switch (bits) {
        case 2:  go_rb.template operator()<2>();  break;
        case 25: go_rb.template operator()<25>(); break;
        case 3:  go_rb.template operator()<3>();  break;
        case 4:  go_rb.template operator()<4>();  break;
        default: return -2;
    }
    return (hipPeekAtLastError() == hipSuccess) ? 0 : -3;
}

} // namespace

// ============================================================================
// Public Host Launchers
// ============================================================================

int launch_opus_k1_proj_wmma(const OpusK1ProjParams& p, StreamHandle stream) {
    if (!validate_opus_k1_proj_params(p)) return -1;
    return dispatch_k1_bits_rb(
        p.bits, p.rb, p.saturate_f16 ? K1EpiMode::WriteF16Sat : K1EpiMode::WriteF16Unsat,
        p.jobs, nullptr, p.num_jobs,
        reinterpret_cast<const k1_half*>(p.x_hat_f16), p.ldx,
        p.x_sum_f32,
        reinterpret_cast<k1_half*>(p.y_f16), p.ldy,
        p.svh_scale, 0.0f, nullptr, nullptr, nullptr, stream);
}

int launch_opus_k1_fused_moe_wmma(const OpusK1MoeParams& p, StreamHandle stream) {
    if (!validate_opus_k1_moe_params(p)) return -1;
    const auto lay = opus_k1_compute_workspace_layout(p.M, p.L, p.FF, p.top_k, p.num_experts, p.rb, p.use_y_partials);
    auto* ws = static_cast<uint8_t*>(p.workspace);
    auto* x_or_y = reinterpret_cast<uint16_t*>(ws + lay.off_x_or_y_f16);
    auto* y_partials = reinterpret_cast<float*>(ws + lay.off_x_or_y_f16);
    auto* h1_or_a1 = reinterpret_cast<uint16_t*>(ws + lay.off_h1_or_a1_f16);
    auto* xsum_w1 = reinterpret_cast<float*>(ws + lay.off_xsum_w1_f32);
    auto* a1_sum = reinterpret_cast<float*>(ws + lay.off_a1_sum_f32);
    auto* tok_idx = reinterpret_cast<int32_t*>(ws + lay.off_tok_idx_i32);
    auto* exp_idx = reinterpret_cast<int32_t*>(ws + lay.off_exp_idx_i32);
    auto* tok_w = reinterpret_cast<float*>(ws + lay.off_tok_w_f32);
    int32_t* pair_to_slot = p.use_y_partials
        ? reinterpret_cast<int32_t*>(ws + lay.off_pair_to_slot_i32)
        : nullptr;
    auto* counts = reinterpret_cast<uint32_t*>(ws + lay.off_counts_u32);
    auto* offsets = reinterpret_cast<uint32_t*>(ws + lay.off_offsets_u32);
    auto* cursors = reinterpret_cast<uint32_t*>(ws + lay.off_cursors_u32);
    auto* w1_cnt = reinterpret_cast<uint32_t*>(ws + lay.off_w1_job_cnt_u32);
    auto* w2_cnt = reinterpret_cast<uint32_t*>(ws + lay.off_w2_job_cnt_u32);
    auto* w1_jobs = reinterpret_cast<OpusK1Job*>(ws + lay.off_w1_jobs);
    auto* w2_jobs = reinterpret_cast<OpusK1Job*>(ws + lay.off_w2_jobs);

    const uint32_t total_pairs = static_cast<uint32_t>(lay.total_pairs);
    const uint32_t pair_blocks = (total_pairs + 255u) / 256u;
    const uint32_t wave_blocks = (total_pairs + 7u) / 8u;

    if (hipMemsetAsync(counts, 0, static_cast<size_t>(p.num_experts) * sizeof(uint32_t), stream) != hipSuccess) {
        return -3;
    }
    if (hipMemsetAsync(a1_sum, 0, static_cast<size_t>(total_pairs) * sizeof(float), stream) != hipSuccess) {
        return -3;
    }
    if (!p.use_y_partials && !p.add_to_y) {
        if (hipMemsetAsync(p.y_out_f32, 0, static_cast<size_t>(p.M) * static_cast<size_t>(p.L) * sizeof(float), stream) != hipSuccess) {
            return -3;
        }
    }

    opus_k1_count_experts_kernel<<<pair_blocks, 256, 0, stream>>>(
        p.topk_ids, total_pairs, p.num_experts, counts);
    opus_k1_build_jobs_kernel<<<1, 256, 0, stream>>>(
        counts, offsets, cursors, p.experts, p.num_experts,
        p.L, p.FF, p.rb,
        static_cast<uint32_t>(lay.max_w1_jobs),
        static_cast<uint32_t>(lay.max_w2_jobs),
        w1_cnt, w2_cnt, w1_jobs, w2_jobs);
    opus_k1_scatter_pairs_kernel<<<pair_blocks, 256, 0, stream>>>(
        p.topk_ids, p.topk_weights, p.experts, total_pairs, p.top_k, p.num_experts,
        cursors, tok_idx, exp_idx, tok_w, pair_to_slot);
    opus_k1_prep_x_wht_xsum_kernel<<<wave_blocks, 256, 0, stream>>>(
        p.x_f32, tok_idx, exp_idx, p.experts, total_pairs, p.L, x_or_y, xsum_w1);
    if (hipPeekAtLastError() != hipSuccess) return -3;

    const float w1_svh_sc = p.use_top12_w2_shift ? kTop12W1SvhScale : 1.0f;
    const float w2_svh_sc = p.use_top12_w2_shift ? kTop12W2SvhScale : 1.0f;
    const float eff_clamp = effective_act_clamp_param(p.act_mode, p.clamp_param, p.use_top12_w2_shift);
    const K1EpiMode w1_epi = (p.act_mode == OpusK1ActMode::HardClampedRelu2)
                                 ? K1EpiMode::W1ActHardF16
                                 : K1EpiMode::W1ActTanhF16;

    // Stage 1: Fused K1 W1 -> FP32 h1 -> clamped_relu2 -> w2_suh -> WHT128 -> FP16 a1_hat + atomicAdd a1_sum
    for (int b = 0; b < kNumBitBuckets; ++b) {
        const int bits = kSupportedBits[b];
        if (p.w1_bits_mask != 0u && ((p.w1_bits_mask & (uint64_t{1} << bits)) == 0u)) continue;
        const int rc = dispatch_k1_bits_rb(
            bits, p.rb, w1_epi,
            w1_jobs + static_cast<size_t>(b) * lay.max_w1_jobs,
            w1_cnt + b, static_cast<uint32_t>(lay.max_w1_jobs),
            reinterpret_cast<const k1_half*>(x_or_y), static_cast<uint32_t>(p.L),
            xsum_w1,
            reinterpret_cast<k1_half*>(h1_or_a1), static_cast<uint32_t>(p.FF),
            w1_svh_sc, eff_clamp, a1_sum, nullptr, nullptr, stream);
        if (rc != 0) return rc;
    }

    // Stage 2: Fused K1 W2 -> deterministic non-atomic y_partials + reduce OR weighted FP32 atomicAdd
    const K1EpiMode w2_epi = p.use_y_partials ? K1EpiMode::W2StoreF32 : K1EpiMode::W2AddF32;
    float* w2_dst = p.use_y_partials ? y_partials : p.y_out_f32;
    for (int b = 0; b < kNumBitBuckets; ++b) {
        const int bits = kSupportedBits[b];
        if (p.w2_bits_mask != 0u && ((p.w2_bits_mask & (uint64_t{1} << bits)) == 0u)) continue;
        const int rc = dispatch_k1_bits_rb(
            bits, p.rb, w2_epi,
            w2_jobs + static_cast<size_t>(b) * lay.max_w2_jobs,
            w2_cnt + b, static_cast<uint32_t>(lay.max_w2_jobs),
            reinterpret_cast<const k1_half*>(h1_or_a1), static_cast<uint32_t>(p.FF),
            a1_sum,
            nullptr, static_cast<uint32_t>(p.L),
            w2_svh_sc, 0.0f, w2_dst, tok_idx, tok_w, stream);
        if (rc != 0) return rc;
    }
    if (p.use_y_partials) {
        const dim3 rg(static_cast<uint32_t>(p.L) >> 7, static_cast<uint32_t>((p.M + 7) / 8));
        opus_k1_reduce_y_partials_kernel<<<rg, 256, 0, stream>>>(
            y_partials, pair_to_slot, p.y_out_f32, p.M, p.L, p.top_k, p.add_to_y);
        if (hipPeekAtLastError() != hipSuccess) return -3;
    }
    return 0;
}

} // namespace opus_k1
} // namespace nemochonk
} // namespace hf
