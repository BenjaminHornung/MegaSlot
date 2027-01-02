// ============================================================================
// WAVE-146-D: Standalone gfx1100 Wave32 HIP Kernels
//   1. w146d_wave32_rans_encode_kernel  (N102-Z8 32-lane interleaved rANS)
//   2. w146d_wave32_rans_decode_kernel  (N102-Z8 16 KiB packed LDS LUT decode)
//   3. w146d_gdp_het_kahan79_blkint8_kernel (N101-H96A slow-79 FP16_ERRFB
//      Kahan residual + fast-689 BLK-INT8(s=2^e) wave-coherent recurrence)
//
// Pure additive standalone TU — ZERO overlap with nemochonk_kernels.cu,
// nemochonk_engine.cu, nemochonk_moe_pool.cu, nemochonk_runtime_lora.cu.
// All runtime flags default "0" in settings_registry.hpp.
// ============================================================================

#include "nefon/nemochonk_w146_d_rans_kahan_whittle.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace w146d {

namespace {

// gfx1100 Wave32 ballot helper returning exact 32-bit lane mask.
__device__ __forceinline__ uint32_t w146d_wave32_ballot(bool pred) noexcept {
    return static_cast<uint32_t>(__ballot(pred ? 1 : 0));
}

__device__ __forceinline__ void w146d_wave_sync() noexcept {
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    __builtin_amdgcn_wave_barrier();
#else
    __syncthreads();
#endif
}

// Fast device float32 max-abs reduction across one 32-lane wave (0 LDS).
__device__ __forceinline__ float w146d_wave32_max_f32(float v) noexcept {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ int w146d_wave32_or_i32(int v) noexcept {
    v |= __shfl_xor(v, 16, 32);
    v |= __shfl_xor(v, 8, 32);
    v |= __shfl_xor(v, 4, 32);
    v |= __shfl_xor(v, 2, 32);
    v |= __shfl_xor(v, 1, 32);
    return v;
}

}  // namespace

// ----------------------------------------------------------------------------
// Kernel 1: Wave32 Interleaved rANS Encoder (N102-Z8)
// Launch geometry: <<<num_chunks, 32>>> (exactly 1 Wave32 per chunk).
// Wire-identical to wave32_rans_encode_cpu (reverse stripe ballot/popcount).
// Shared memory: freq[256] + cdf[256] = 1,024 B LDS (1 KiB << 16 KiB).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32, 8)
void w146d_wave32_rans_encode_kernel(
    const uint8_t*  __restrict__ d_raw,
    const uint32_t* __restrict__ d_raw_offsets,
    const uint32_t* __restrict__ d_raw_lens,
    const uint16_t* __restrict__ d_freq_tables, // [num_chunks * 256]
    const uint16_t* __restrict__ d_cdf_tables,  // [num_chunks * 256]
    uint8_t*        __restrict__ d_stream_out,
    const uint32_t* __restrict__ d_stream_offsets,
    uint32_t        stream_cap_per_chunk,
    uint32_t*       __restrict__ d_final_states, // [num_chunks * 32]
    uint32_t*       __restrict__ d_stream_lens,  // [num_chunks]
    int*            __restrict__ d_error_flag)
{
    __shared__ uint16_t s_freq[kRansAlphabet];
    __shared__ uint16_t s_cdf[kRansAlphabet];

    const uint32_t chunk = blockIdx.x;
    const uint32_t lane  = threadIdx.x;

    // Cooperative coalesced load of 256-entry freq/cdf tables into LDS.
    const uint16_t* g_freq = d_freq_tables + static_cast<size_t>(chunk) * kRansAlphabet;
    const uint16_t* g_cdf  = d_cdf_tables  + static_cast<size_t>(chunk) * kRansAlphabet;
    for (uint32_t i = lane; i < kRansAlphabet; i += kRansLanes) {
        s_freq[i] = g_freq[i];
        s_cdf[i]  = g_cdf[i];
    }
    w146d_wave_sync();

    const uint32_t raw_len = d_raw_lens[chunk];
    uint32_t state = kRansLowerBound;
    uint32_t cursor = 0u;

    if (raw_len > 0u) {
        const uint8_t* in_ptr  = d_raw + d_raw_offsets[chunk];
        uint8_t*       out_ptr = d_stream_out + d_stream_offsets[chunk];

        const uint32_t full_stripes = raw_len / kRansLanes;
        const uint32_t tail_len     = raw_len % kRansLanes;
        const uint32_t num_stripes  = full_stripes + (tail_len > 0u ? 1u : 0u);

        for (uint32_t rev = 0u; rev < num_stripes; ++rev) {
            const uint32_t stripe_idx   = num_stripes - 1u - rev;
            const uint32_t base         = stripe_idx * kRansLanes;
            const uint32_t active_lanes = (stripe_idx == full_stripes) ? tail_len : kRansLanes;
            const bool     active       = (lane < active_lanes);

            uint32_t sym = 0u;
            uint32_t f   = 1u;
            uint32_t c   = 0u;
            if (active) {
                sym = static_cast<uint32_t>(in_ptr[base + lane]);
                f   = static_cast<uint32_t>(s_freq[sym]);
                c   = static_cast<uint32_t>(s_cdf[sym]);
                if (f == 0u) {
                    atomicOr(d_error_flag, static_cast<int>(Status::CorruptModel));
                    f = 1u;
                }
            }

            // Up to 2 deterministic ballot renormalization passes.
            const uint32_t xmax = kRansXmaxUnit * f;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const bool need_emit = active && (state >= xmax);
                const uint32_t mask  = w146d_wave32_ballot(need_emit);
                if (mask == 0u) break;
                const uint32_t emitted = popc_u32(mask);
                if (cursor + emitted > stream_cap_per_chunk) {
                    if (lane == 0u) {
                        atomicOr(d_error_flag, static_cast<int>(Status::CapacityFull));
                    }
                    return;
                }
                if (need_emit) {
                    const uint32_t rank = popc_below_u32(mask, lane);
                    out_ptr[cursor + rank] = static_cast<uint8_t>(state & 0xFFu);
                    state >>= 8;
                }
                cursor += emitted;
            }

            if (active) {
                const uint32_t q = state / f;
                const uint32_t r = state - q * f;
                state = (q << kRansProbBits) + r + c;
            }
        }
    }

    d_final_states[static_cast<size_t>(chunk) * kRansLanes + lane] = state;
    if (lane == 0u) {
        d_stream_lens[chunk] = cursor;
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: Wave32 Interleaved rANS Decoder (N102-Z8)
// Launch geometry: <<<num_chunks, 32>>> (exactly 1 Wave32 per chunk).
// Shared memory: packed 4096-entry LUT = EXACTLY 16,384 B (16 KiB LDS).
// Single-cycle packed symbol+freq+cdf lookup per lane.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32, 2)
void w146d_wave32_rans_decode_kernel(
    const uint8_t*  __restrict__ d_stream_in,
    const uint32_t* __restrict__ d_stream_offsets,
    const uint32_t* __restrict__ d_stream_lens,
    const uint32_t* __restrict__ d_final_states, // [num_chunks * 32]
    const uint32_t* __restrict__ d_packed_luts,  // [num_chunks * 4096]
    uint8_t*        __restrict__ d_raw_out,
    const uint32_t* __restrict__ d_raw_offsets,
    const uint32_t* __restrict__ d_raw_lens,
    int*            __restrict__ d_error_flag)
{
    __shared__ uint32_t s_lut[kRansProbScale]; // EXACTLY 16,384 B = 16 KiB LDS

    const uint32_t chunk = blockIdx.x;
    const uint32_t lane  = threadIdx.x;

    const uint32_t* g_lut = d_packed_luts + static_cast<size_t>(chunk) * kRansProbScale;
    for (uint32_t i = lane; i < kRansProbScale; i += kRansLanes) {
        s_lut[i] = g_lut[i];
    }
    w146d_wave_sync();

    const uint32_t raw_len = d_raw_lens[chunk];
    if (raw_len == 0u) return;

    const uint8_t* in_ptr  = d_stream_in + d_stream_offsets[chunk];
    uint8_t*       out_ptr = d_raw_out + d_raw_offsets[chunk];
    uint32_t state  = d_final_states[static_cast<size_t>(chunk) * kRansLanes + lane];
    uint32_t cursor = d_stream_lens[chunk];

    const uint32_t full_stripes = raw_len / kRansLanes;
    const uint32_t tail_len     = raw_len % kRansLanes;
    const uint32_t num_stripes  = full_stripes + (tail_len > 0u ? 1u : 0u);

    for (uint32_t stripe_idx = 0u; stripe_idx < num_stripes; ++stripe_idx) {
        const uint32_t base         = stripe_idx * kRansLanes;
        const uint32_t active_lanes = (stripe_idx == full_stripes) ? tail_len : kRansLanes;
        const bool     active       = (lane < active_lanes);

        if (active) {
            const uint32_t slot = state & (kRansProbScale - 1u);
            const uint32_t e    = s_lut[slot];
            const uint8_t  sym  = rans_lut_sym(e);
            const uint32_t f    = rans_lut_freq(e);
            const uint32_t c    = rans_lut_cdf(e);
            out_ptr[base + lane] = sym;
            state = f * (state >> kRansProbBits) + (slot - c);
        }

        // Exact reverse ballot renormalization passes (pass 1 then pass 0).
        #pragma unroll
        for (int pass = 1; pass >= 0; --pass) {
            const uint32_t thr   = (pass == 1) ? kRansRenormPass1Thr : kRansLowerBound;
            const bool need_pull = active && (state < thr);
            const uint32_t mask  = w146d_wave32_ballot(need_pull);
            if (mask == 0u) continue;
            const uint32_t needed = popc_u32(mask);
            if (cursor < needed) {
                if (lane == 0u) {
                    atomicOr(d_error_flag, static_cast<int>(Status::TruncatedInput));
                }
                return;
            }
            cursor -= needed;
            if (need_pull) {
                const uint32_t rank = popc_below_u32(mask, lane);
                state = (state << 8) | static_cast<uint32_t>(in_ptr[cursor + rank]);
            }
        }
    }

    if (cursor != 0u || state != kRansLowerBound) {
        atomicOr(d_error_flag, static_cast<int>(Status::CorruptModel));
    }
}

// ----------------------------------------------------------------------------
// Kernel 3: Hetero GDP-H3 Slow-79 Kahan (FP16_ERRFB) + Fast-689 BLK-INT8(s=2^e)
// Launch geometry: <<<num_rows, 32>>> (1 Wave32 owns 1 64-element row: 2 elems/lane).
//
// Zero LDS usage, zero VGPR/SGPR spills, zero private segment!
// Slow-79 heads (is_slow_head[head_id] != 0) execute strict wave-coherent
// 1-scalar Kahan residual recurrence in FP16 + carry c.
// Fast-689 heads execute BLK-INT8(s=2^e) with register-only __shfl_xor maxabs.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32, 8)
void w146d_gdp_het_kahan79_blkint8_kernel(
    uint16_t*       __restrict__ d_slow_state_fp16,  // [slow_rows * 64]
    float*          __restrict__ d_slow_carry_f32,   // [slow_rows * 64]
    int8_t*         __restrict__ d_fast_state_i8,    // [fast_rows * 64]
    int8_t*         __restrict__ d_fast_exp2,        // [fast_rows]
    const float*    __restrict__ d_u_rows,           // [total_rows * 64]
    const float*    __restrict__ d_lambda_per_row,   // [total_rows]
    const uint8_t*  __restrict__ d_is_slow_row,      // [total_rows] (1=slow79, 0=fast689)
    const uint32_t* __restrict__ d_row_local_idx,    // [total_rows] index into slow or fast pool
    uint32_t                     total_rows,
    int*            __restrict__ d_error_flag)
{
    const uint32_t row  = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= total_rows) return;

    const float lam = d_lambda_per_row[row];
    const uint32_t i0 = lane;
    const uint32_t i1 = lane + kRansLanes; // 32..63
    const float u0 = d_u_rows[static_cast<size_t>(row) * kBlkInt8Block + i0];
    const float u1 = d_u_rows[static_cast<size_t>(row) * kBlkInt8Block + i1];

    const int bad_in = (!is_finite_f32(lam) || !is_finite_f32(u0) || !is_finite_f32(u1)) ? 1 : 0;
    if (w146d_wave32_or_i32(bad_in) != 0) {
        if (lane == 0u) {
            atomicOr(d_error_flag, static_cast<int>(Status::NonFiniteInput));
        }
        return;
    }

    const uint32_t local_row = d_row_local_idx[row];
    const size_t base = static_cast<size_t>(local_row) * kBlkInt8Block;

    if (d_is_slow_row[row] != 0u) {
        // ---- Slow-79 Path: wave-coherent FP16_ERRFB (1-scalar Kahan residual) ----
        uint16_t s0 = d_slow_state_fp16[base + i0];
        uint16_t s1 = d_slow_state_fp16[base + i1];
        float    c0 = d_slow_carry_f32[base + i0];
        float    c1 = d_slow_carry_f32[base + i1];

        const bool ok0 = kahan_fp16_step(s0, c0, lam, u0);
        const bool ok1 = kahan_fp16_step(s1, c1, lam, u1);
        const int bad = (!ok0 || !ok1) ? 1 : 0;
        if (w146d_wave32_or_i32(bad) != 0) {
            if (lane == 0u) {
                atomicOr(d_error_flag, static_cast<int>(Status::NonFiniteInput));
            }
            return;
        }
        w146d_wave_sync();
        d_slow_state_fp16[base + i0] = s0;
        d_slow_state_fp16[base + i1] = s1;
        d_slow_carry_f32[base + i0]  = c0;
        d_slow_carry_f32[base + i1]  = c1;
        return;
    }

    // ---- Fast-689 Path: BLK-INT8(s=2^e), pure register Wave32 reduction ----
    const int e_old = static_cast<int>(d_fast_exp2[local_row]);
    if (e_old < -126 || e_old > 127) {
        if (lane == 0u) {
            atomicOr(d_error_flag, static_cast<int>(Status::InvalidParam));
        }
        return;
    }

    const float scale_old = pow2_f32(e_old);
    const float v0 = lam * (static_cast<float>(d_fast_state_i8[base + i0]) * scale_old) + u0;
    const float v1 = lam * (static_cast<float>(d_fast_state_i8[base + i1]) * scale_old) + u1;

    const int bad_v = (!is_finite_f32(v0) || !is_finite_f32(v1)) ? 1 : 0;
    if (w146d_wave32_or_i32(bad_v) != 0) {
        if (lane == 0u) {
            atomicOr(d_error_flag, static_cast<int>(Status::NonFiniteInput));
        }
        return;
    }

    const float local_max = fmaxf(fabsf(v0), fabsf(v1));
    const float row_max   = w146d_wave32_max_f32(local_max);

    int e_new = kBlkInt8MinExp;
    if (row_max > 0.0f) {
        const float need_scale = row_max * (1.0f / 127.0f);
        uint32_t nb = 0u;
        std::memcpy(&nb, &need_scale, sizeof(nb));
        e_new = static_cast<int>((nb >> 23) & 0xFFu) - 127;
        if ((nb & 0x007FFFFFu) != 0u) ++e_new;
        if (e_new > kBlkInt8MaxExp) {
            if (lane == 0u) {
                atomicOr(d_error_flag, static_cast<int>(Status::NonFiniteInput));
            }
            return;
        }
        if (e_new < kBlkInt8MinExp) e_new = kBlkInt8MinExp;
    }

    const float inv_scale = pow2_f32(-e_new);
    float q0 = rintf(v0 * inv_scale);
    float q1 = rintf(v1 * inv_scale);
    q0 = fminf(fmaxf(q0, -127.0f), 127.0f);
    q1 = fminf(fmaxf(q1, -127.0f), 127.0f);

    d_fast_state_i8[base + i0] = static_cast<int8_t>(static_cast<int>(q0));
    d_fast_state_i8[base + i1] = static_cast<int8_t>(static_cast<int>(q1));
    if (lane == 0u) {
        d_fast_exp2[local_row] = static_cast<int8_t>(e_new);
    }
}

}  // namespace w146d
}  // namespace nemochonk
}  // namespace hf
