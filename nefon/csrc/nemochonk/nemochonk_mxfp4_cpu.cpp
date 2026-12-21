#include "nemochonk_mxfp4_cpu.hpp"
#include "env_compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__amd64__))
#define NEMOCHONK_HAS_X86_AVX512_TARGET 1
#define NEMOCHONK_AVX512_TARGET __attribute__((target("avx512f,avx512bw,avx512vl")))
#include <immintrin.h>
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#define NEMOCHONK_HAS_X86_AVX512_TARGET 1
#define NEMOCHONK_AVX512_TARGET
#include <immintrin.h>
#else
#define NEMOCHONK_HAS_X86_AVX512_TARGET 0
#define NEMOCHONK_AVX512_TARGET
#endif

namespace hf {
namespace nemochonk {

namespace {

alignas(16) constexpr int8_t kE2M1x2Cpu[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

constexpr int kStackBlockCap = 1024;
constexpr int kBatchStripMax = 4;
constexpr int kBatchHiddenTile = 512; // 4 * 512 * 4B = 8 KB (L1-resident)

inline float cpu_ue8m0_to_f32(uint8_t e) noexcept {
    const uint32_t bits = (e == 0u)
        ? 0x00400000u
        : ((e == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(e) << 23));
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float clamped_relu2_cpu(float v, float clamp_scale) noexcept {
    if (v <= 0.0f) {
        return 0.0f;
    }
    if (clamp_scale > 0.0f) {
        const float t = clamp_scale * std::tanh(v / clamp_scale);
        return t * t;
    }
    return v * v;
}

inline void prefetch_row_t0(const uint8_t* q_ptr, const uint8_t* s_ptr) noexcept {
#if NEMOCHONK_HAS_X86_AVX512_TARGET
    _mm_prefetch(reinterpret_cast<const char*>(q_ptr), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(q_ptr + 64), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(s_ptr), _MM_HINT_T0);
#else
    (void)q_ptr;
    (void)s_ptr;
#endif
}

inline bool act_active_scalar(float v, float act_zero_thresh) noexcept {
    return (act_zero_thresh <= 0.0f) ? (v != 0.0f) : (std::fabs(v) > act_zero_thresh);
}

// Encodes (g << 2) | half_mask, where bit 0 = elements [0..15] active, bit 1 = elements [16..31] active.
inline int collect_nonzero_blocks_scalar(
    const float* h,
    int g_begin,
    int g_end,
    int* active_blocks,
    float act_zero_thresh) noexcept
{
    int n_active = 0;
    for (int g = g_begin; g < g_end; ++g) {
        const float* hg = h + size_t(g) * 32;
        int hm = 0;
        for (int i = 0; i < 16; ++i) {
            if (act_active_scalar(hg[i], act_zero_thresh)) {
                hm |= 1;
                break;
            }
        }
        for (int i = 16; i < 32; ++i) {
            if (act_active_scalar(hg[i], act_zero_thresh)) {
                hm |= 2;
                break;
            }
        }
        if (hm != 0) {
            active_blocks[n_active++] = (g << 2) | hm;
        }
    }
    return n_active;
}

inline float mxfp4_group_dot_scalar(
    const uint8_t* qg,
    uint8_t s_byte,
    const float* xg) noexcept
{
    const float sc = cpu_ue8m0_to_f32(s_byte) * 0.5f;
    float gsum = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const uint8_t b = qg[i];
        gsum += static_cast<float>(kE2M1x2Cpu[b & 0x0Fu]) * xg[2 * i + 0] +
                static_cast<float>(kE2M1x2Cpu[b >> 4])    * xg[2 * i + 1];
    }
    return gsum * sc;
}

inline float mxfp4_vec_dot_active_blocks_scalar(
    const uint8_t* w_q_row,
    const uint8_t* w_s_row,
    const float* x,
    const int* active_blocks,
    int n_active) noexcept
{
    float total = 0.0f;
    for (int k = 0; k < n_active; ++k) {
        const int packed = active_blocks[k];
        const int g = packed >> 2;
        const int hm = packed & 3;
        const uint8_t* qg = w_q_row + size_t(g) * 16;
        const float* xg = x + size_t(g) * 32;
        const float sc = cpu_ue8m0_to_f32(w_s_row[g]) * 0.5f;
        float gsum = 0.0f;
        if (hm & 1) {
            for (int i = 0; i < 8; ++i) {
                const uint8_t b = qg[i];
                gsum += static_cast<float>(kE2M1x2Cpu[b & 0x0Fu]) * xg[2 * i + 0] +
                        static_cast<float>(kE2M1x2Cpu[b >> 4])    * xg[2 * i + 1];
            }
        }
        if (hm & 2) {
            for (int i = 8; i < 16; ++i) {
                const uint8_t b = qg[i];
                gsum += static_cast<float>(kE2M1x2Cpu[b & 0x0Fu]) * xg[2 * i + 0] +
                        static_cast<float>(kE2M1x2Cpu[b >> 4])    * xg[2 * i + 1];
            }
        }
        total += gsum * sc;
    }
    return total;
}

inline float mxfp4_partial_block_dot_scalar(
    const uint8_t* w_q_row,
    const uint8_t* w_s_row,
    const float* x,
    int g,
    int i_begin,
    int i_end,
    float act_zero_thresh) noexcept
{
    const float* xg = x + size_t(g) * 32;
    bool any_nz = false;
    for (int i = i_begin; i < i_end; ++i) {
        if (act_active_scalar(xg[i], act_zero_thresh)) {
            any_nz = true;
            break;
        }
    }
    if (!any_nz) {
        return 0.0f;
    }
    const float sc = cpu_ue8m0_to_f32(w_s_row[g]) * 0.5f;
    const uint8_t* qg = w_q_row + size_t(g) * 16;
    float gsum = 0.0f;
    for (int i = i_begin; i < i_end; ++i) {
        if (!act_active_scalar(xg[i], act_zero_thresh)) {
            continue;
        }
        const uint8_t b = qg[i >> 1];
        const uint8_t nib = (i & 1) ? (b >> 4) : (b & 0x0Fu);
        gsum += static_cast<float>(kE2M1x2Cpu[nib]) * xg[i];
    }
    return gsum * sc;
}

#if NEMOCHONK_HAS_X86_AVX512_TARGET

NEMOCHONK_AVX512_TARGET inline void decode_mxfp4_group_avx512(
    const uint8_t* q_ptr,
    uint8_t s_byte,
    const __m256i& lut256,
    const __m128i& mask0f,
    __m512& w0,
    __m512& w1,
    __m512& vscale) noexcept
{
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_ptr));
    const __m128i lo = _mm_and_si128(packed, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask0f);
    const __m128i elem_0_15  = _mm_unpacklo_epi8(lo, hi);
    const __m128i elem_16_31 = _mm_unpackhi_epi8(lo, hi);
    const __m256i idx32 = _mm256_inserti128_si256(_mm256_castsi128_si256(elem_0_15), elem_16_31, 1);

    const __m256i w32_i8 = _mm256_shuffle_epi8(lut256, idx32);
    const __m128i w_lo_i8 = _mm256_castsi256_si128(w32_i8);
    const __m128i w_hi_i8 = _mm256_extracti128_si256(w32_i8, 1);

    w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_lo_i8));
    w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_hi_i8));
    vscale = _mm512_set1_ps(cpu_ue8m0_to_f32(s_byte) * 0.5f);
}

NEMOCHONK_AVX512_TARGET inline __m512 decode_mxfp4_half_avx512(
    const uint8_t* q_half_ptr,
    const __m128i& lut128,
    const __m128i& mask0f) noexcept
{
    const __m128i packed8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q_half_ptr));
    const __m128i lo = _mm_and_si128(packed8, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed8, 4), mask0f);
    const __m128i idx16 = _mm_unpacklo_epi8(lo, hi);
    const __m128i w16_i8 = _mm_shuffle_epi8(lut128, idx16);
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w16_i8));
}

NEMOCHONK_AVX512_TARGET inline int collect_nonzero_blocks_avx512(
    const float* h,
    int g_begin,
    int g_end,
    int* active_blocks,
    float act_zero_thresh) noexcept
{
    const __m512 zero = _mm512_setzero_ps();
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vthresh = _mm512_set1_ps(act_zero_thresh);
    const bool use_thresh = (act_zero_thresh > 0.0f);
    int n_active = 0;
    for (int g = g_begin; g < g_end; ++g) {
        const float* hg = h + size_t(g) * 32;
        const __m512 h0 = _mm512_loadu_ps(hg);
        const __m512 h1 = _mm512_loadu_ps(hg + 16);
        const __mmask16 m0 = use_thresh
            ? _mm512_cmp_ps_mask(_mm512_and_ps(h0, abs_mask), vthresh, _CMP_GT_OQ)
            : _mm512_cmp_ps_mask(h0, zero, _CMP_NEQ_UQ);
        const __mmask16 m1 = use_thresh
            ? _mm512_cmp_ps_mask(_mm512_and_ps(h1, abs_mask), vthresh, _CMP_GT_OQ)
            : _mm512_cmp_ps_mask(h1, zero, _CMP_NEQ_UQ);
        const int hm = (m0 != 0 ? 1 : 0) | (m1 != 0 ? 2 : 0);
        if (hm != 0) {
            active_blocks[n_active++] = (g << 2) | hm;
        }
    }
    return n_active;
}

NEMOCHONK_AVX512_TARGET inline float mxfp4_vec_dot_avx512_impl(
    const uint8_t* w_q_row,
    const uint8_t* w_s_row,
    const float* x,
    int K) noexcept
{
    const int ng = K >> 5;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2M1x2Cpu));
    const __m256i lut256 = _mm256_inserti128_si256(_mm256_castsi128_si256(lut128), lut128, 1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    int g = 0;
    for (; g + 1 < ng; g += 2) {
        if (g + 4 < ng) {
            _mm_prefetch(reinterpret_cast<const char*>(w_q_row + size_t(g + 4) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w_s_row + size_t(g + 4)), _MM_HINT_T0);
        }

        __m512 w0a, w1a, vscalea;
        decode_mxfp4_group_avx512(
            w_q_row + size_t(g) * 16, w_s_row[g], lut256, mask0f, w0a, w1a, vscalea);
        const float* xga = x + size_t(g) * 32;
        const __m512 proda = _mm512_fmadd_ps(
            w1a, _mm512_loadu_ps(xga + 16), _mm512_mul_ps(w0a, _mm512_loadu_ps(xga)));
        acc0 = _mm512_fmadd_ps(proda, vscalea, acc0);

        __m512 w0b, w1b, vscaleb;
        decode_mxfp4_group_avx512(
            w_q_row + size_t(g + 1) * 16, w_s_row[g + 1], lut256, mask0f, w0b, w1b, vscaleb);
        const float* xgb = x + size_t(g + 1) * 32;
        const __m512 prodb = _mm512_fmadd_ps(
            w1b, _mm512_loadu_ps(xgb + 16), _mm512_mul_ps(w0b, _mm512_loadu_ps(xgb)));
        acc1 = _mm512_fmadd_ps(prodb, vscaleb, acc1);
    }
    if (g < ng) {
        __m512 w0, w1, vscale;
        decode_mxfp4_group_avx512(
            w_q_row + size_t(g) * 16, w_s_row[g], lut256, mask0f, w0, w1, vscale);
        const float* xg = x + size_t(g) * 32;
        const __m512 prod = _mm512_fmadd_ps(
            w1, _mm512_loadu_ps(xg + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(xg)));
        acc0 = _mm512_fmadd_ps(prod, vscale, acc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

NEMOCHONK_AVX512_TARGET inline void accum_active_group_avx512(
    const uint8_t* w_q_row,
    const uint8_t* w_s_row,
    const float* x,
    int packed_entry,
    const __m128i& lut128,
    const __m256i& lut256,
    const __m128i& mask0f,
    __m512& acc) noexcept
{
    const int g = packed_entry >> 2;
    const int hm = packed_entry & 3;
    const uint8_t* qg = w_q_row + size_t(g) * 16;
    const float* xg = x + size_t(g) * 32;
    const __m512 vscale = _mm512_set1_ps(cpu_ue8m0_to_f32(w_s_row[g]) * 0.5f);
    if (hm == 3) {
        __m512 w0, w1, vs_unused;
        decode_mxfp4_group_avx512(qg, w_s_row[g], lut256, mask0f, w0, w1, vs_unused);
        const __m512 prod = _mm512_fmadd_ps(
            w1, _mm512_loadu_ps(xg + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(xg)));
        acc = _mm512_fmadd_ps(prod, vscale, acc);
    } else if (hm == 1) {
        const __m512 w0 = decode_mxfp4_half_avx512(qg, lut128, mask0f);
        const __m512 prod = _mm512_mul_ps(w0, _mm512_loadu_ps(xg));
        acc = _mm512_fmadd_ps(prod, vscale, acc);
    } else {
        const __m512 w1 = decode_mxfp4_half_avx512(qg + 8, lut128, mask0f);
        const __m512 prod = _mm512_mul_ps(w1, _mm512_loadu_ps(xg + 16));
        acc = _mm512_fmadd_ps(prod, vscale, acc);
    }
}

NEMOCHONK_AVX512_TARGET inline float mxfp4_vec_dot_active_blocks_avx512(
    const uint8_t* w_q_row,
    const uint8_t* w_s_row,
    const float* x,
    const int* active_blocks,
    int n_active,
    const __m128i& lut128,
    const __m256i& lut256,
    const __m128i& mask0f) noexcept
{
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    int k = 0;
    for (; k + 1 < n_active; k += 2) {
        if (k + 4 < n_active) {
            const int g_pf = active_blocks[k + 4] >> 2;
            _mm_prefetch(reinterpret_cast<const char*>(w_q_row + size_t(g_pf) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w_s_row + size_t(g_pf)), _MM_HINT_T0);
        }
        accum_active_group_avx512(w_q_row, w_s_row, x, active_blocks[k], lut128, lut256, mask0f, acc0);
        accum_active_group_avx512(w_q_row, w_s_row, x, active_blocks[k + 1], lut128, lut256, mask0f, acc1);
    }
    if (k < n_active) {
        accum_active_group_avx512(w_q_row, w_s_row, x, active_blocks[k], lut128, lut256, mask0f, acc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

NEMOCHONK_AVX512_TARGET void mxfp4_gemv_avx512_impl(
    const uint8_t* W_q,
    const uint8_t* W_s,
    const float* x,
    float* y,
    int N,
    int K) noexcept
{
    const size_t q_stride = size_t(K >> 1);
    const size_t s_stride = size_t(K >> 5);
    for (int n = 0; n < N; ++n) {
        if (n + 2 < N) {
            prefetch_row_t0(W_q + size_t(n + 2) * q_stride, W_s + size_t(n + 2) * s_stride);
        }
        y[n] = mxfp4_vec_dot_avx512_impl(
            W_q + size_t(n) * q_stride,
            W_s + size_t(n) * s_stride,
            x, K);
    }
}

NEMOCHONK_AVX512_TARGET void mxfp4_moe_w1_tile_avx512(
    const uint8_t* w1_q,
    const uint8_t* w1_s,
    const float* x_latent,
    int latent_dim,
    int j0,
    int j1,
    float clamp_scale,
    float* h_out) noexcept
{
    const size_t q_stride = size_t(latent_dim >> 1);
    const size_t s_stride = size_t(latent_dim >> 5);
    for (int j = j0; j < j1; ++j) {
        if (j + 2 < j1) {
            prefetch_row_t0(w1_q + size_t(j + 2) * q_stride, w1_s + size_t(j + 2) * s_stride);
        }
        const float v = mxfp4_vec_dot_avx512_impl(
            w1_q + size_t(j) * q_stride,
            w1_s + size_t(j) * s_stride,
            x_latent, latent_dim);
        h_out[j] = clamped_relu2_cpu(v, clamp_scale);
    }
}

NEMOCHONK_AVX512_TARGET void mxfp4_moe_w2_accum_rows_avx512(
    const uint8_t* const* w2_q_ptrs,
    const uint8_t* const* w2_s_ptrs,
    const float* weights,
    const float* inter_all,
    int num_experts,
    float* y_out,
    int d0,
    int d_end,
    int FF,
    float act_zero_thresh) noexcept
{
    const int ng = FF >> 5;
    const size_t q_stride = size_t(FF >> 1);
    const size_t s_stride = size_t(FF >> 5);

    std::vector<int> expert_active(size_t(num_experts) * size_t(ng));
    std::vector<int> expert_counts(size_t(num_experts), 0);
    for (int e = 0; e < num_experts; ++e) {
        if (weights[e] == 0.0f) {
            continue;
        }
        const float* inter = inter_all + size_t(e) * size_t(FF);
        expert_counts[size_t(e)] = collect_nonzero_blocks_avx512(
            inter, 0, ng, expert_active.data() + size_t(e) * size_t(ng), act_zero_thresh);
    }

    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2M1x2Cpu));
    const __m256i lut256 = _mm256_inserti128_si256(_mm256_castsi128_si256(lut128), lut128, 1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    for (int d = d0; d < d_end; ++d) {
        float acc = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            const int n_act = expert_counts[size_t(e)];
            if (n_act == 0) {
                continue;
            }
            const int* act = expert_active.data() + size_t(e) * size_t(ng);
            if (d + 1 < d_end) {
                const int g0 = act[0] >> 2;
                _mm_prefetch(reinterpret_cast<const char*>(w2_q_ptrs[e] + size_t(d + 1) * q_stride + size_t(g0) * 16), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w2_s_ptrs[e] + size_t(d + 1) * s_stride + size_t(g0)), _MM_HINT_T0);
            }
            const float* inter = inter_all + size_t(e) * size_t(FF);
            acc += weights[e] * mxfp4_vec_dot_active_blocks_avx512(
                w2_q_ptrs[e] + size_t(d) * q_stride,
                w2_s_ptrs[e] + size_t(d) * s_stride,
                inter, act, n_act, lut128, lut256, mask0f);
        }
        y_out[d] = acc;
    }
}

NEMOCHONK_AVX512_TARGET void mxfp4_moe_w2_accum_range_avx512(
    const uint8_t* w2_q,
    const uint8_t* w2_s,
    const float* h_full,
    int hidden_dim,
    int g_full_begin,
    int g_full_end,
    int r0,
    int r1,
    int out_row_begin,
    int out_row_end,
    float weight,
    float* out_accum,
    float act_zero_thresh) noexcept
{
    const size_t q_stride = size_t(hidden_dim >> 1);
    const size_t s_stride = size_t(hidden_dim >> 5);
    const int n_full = std::max(0, g_full_end - g_full_begin);

    int stack_active[kStackBlockCap];
    std::vector<int> heap_active;
    int* active_blocks = stack_active;
    if (n_full > kStackBlockCap) {
        heap_active.resize(size_t(n_full));
        active_blocks = heap_active.data();
    }
    const int n_active = (n_full > 0)
        ? collect_nonzero_blocks_avx512(h_full, g_full_begin, g_full_end, active_blocks, act_zero_thresh)
        : 0;

    // Optional left/right unaligned sub-block edges when [r0, r1) is not 32-aligned.
    const bool has_single_partial = (g_full_begin > g_full_end);
    int left_g = -1, left_i0 = 0, left_i1 = 0;
    int right_g = -1, right_i0 = 0, right_i1 = 0;
    if (has_single_partial) {
        const int g = r0 >> 5;
        const int g_base = g << 5;
        const int i0 = r0 - g_base;
        const int i1 = r1 - g_base;
        for (int i = i0; i < i1; ++i) {
            if (act_active_scalar(h_full[g_base + i], act_zero_thresh)) {
                left_g = g;
                left_i0 = i0;
                left_i1 = i1;
                break;
            }
        }
    } else {
        if (r0 < g_full_begin * 32) {
            const int g = r0 >> 5;
            const int g_base = g << 5;
            const int i0 = r0 - g_base;
            for (int i = i0; i < 32; ++i) {
                if (act_active_scalar(h_full[g_base + i], act_zero_thresh)) {
                    left_g = g;
                    left_i0 = i0;
                    left_i1 = 32;
                    break;
                }
            }
        }
        if (g_full_end * 32 < r1) {
            const int g = g_full_end;
            const int g_base = g << 5;
            const int i1 = r1 - g_base;
            for (int i = 0; i < i1; ++i) {
                if (act_active_scalar(h_full[g_base + i], act_zero_thresh)) {
                    right_g = g;
                    right_i0 = 0;
                    right_i1 = i1;
                    break;
                }
            }
        }
    }

    if (n_active == 0 && left_g < 0 && right_g < 0) {
        return;
    }

    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2M1x2Cpu));
    const __m256i lut256 = _mm256_inserti128_si256(_mm256_castsi128_si256(lut128), lut128, 1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    for (int d = out_row_begin; d < out_row_end; ++d) {
        const uint8_t* q_row = w2_q + size_t(d) * q_stride;
        const uint8_t* s_row = w2_s + size_t(d) * s_stride;
        if (n_active > 0 && d + 1 < out_row_end) {
            const int g0 = active_blocks[0] >> 2;
            _mm_prefetch(reinterpret_cast<const char*>(w2_q + size_t(d + 1) * q_stride + size_t(g0) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2_s + size_t(d + 1) * s_stride + size_t(g0)), _MM_HINT_T0);
        }
        float dot = (n_active > 0)
            ? mxfp4_vec_dot_active_blocks_avx512(q_row, s_row, h_full, active_blocks, n_active, lut128, lut256, mask0f)
            : 0.0f;
        if (left_g >= 0) {
            dot += mxfp4_partial_block_dot_scalar(q_row, s_row, h_full, left_g, left_i0, left_i1, act_zero_thresh);
        }
        if (right_g >= 0) {
            dot += mxfp4_partial_block_dot_scalar(q_row, s_row, h_full, right_g, right_i0, right_i1, act_zero_thresh);
        }
        out_accum[d] += weight * dot;
    }
}

template <int BS>
NEMOCHONK_AVX512_TARGET void mxfp4_moe_expert_strip_avx512(
    const uint8_t* w1_q,
    const uint8_t* w1_s,
    const uint8_t* w2_q,
    const uint8_t* w2_s,
    const float* x_strip,
    const float* w_strip,
    int latent_dim,
    int hidden_dim,
    int hidden_begin,
    int hidden_end,
    float clamp_scale,
    float* out_strip,
    float act_zero_thresh) noexcept
{
    static_assert(BS >= 1 && BS <= kBatchStripMax, "strip size must be in [1, 4]");
    bool any_nonzero_weight = false;
    float tok_w[BS];
    for (int t = 0; t < BS; ++t) {
        tok_w[t] = w_strip ? w_strip[t] : 1.0f;
        if (tok_w[t] != 0.0f) {
            any_nonzero_weight = true;
        }
    }
    if (!any_nonzero_weight) {
        return;
    }

    const int ng_lat = latent_dim >> 5;
    const size_t w1_q_stride = size_t(latent_dim >> 1);
    const size_t w1_s_stride = size_t(ng_lat);
    const size_t w2_q_stride = size_t(hidden_dim >> 1);
    const size_t w2_s_stride = size_t(hidden_dim >> 5);

    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2M1x2Cpu));
    const __m256i lut256 = _mm256_inserti128_si256(_mm256_castsi128_si256(lut128), lut128, 1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vthresh = _mm512_set1_ps(act_zero_thresh);
    const bool use_thresh = (act_zero_thresh > 0.0f);

    alignas(64) float h_tile[BS][kBatchHiddenTile];
    int active_g_global[kBatchHiddenTile >> 5];
    int active_g_local_packed[kBatchHiddenTile >> 5];

    for (int j_tile = hidden_begin; j_tile < hidden_end; j_tile += kBatchHiddenTile) {
        const int j_end = std::min(hidden_end, j_tile + kBatchHiddenTile);
        const int tile_len = j_end - j_tile;
        const int tile_ng = tile_len >> 5;
        const int g_tile_base = j_tile >> 5;

        // 1. W1 + ClampedReLU2 across all BS tokens in the strip, reusing w1 weights once per block.
        for (int j = j_tile; j < j_end; ++j) {
            const uint8_t* q_row = w1_q + size_t(j) * w1_q_stride;
            const uint8_t* s_row = w1_s + size_t(j) * w1_s_stride;
            if (j + 2 < j_end) {
                prefetch_row_t0(w1_q + size_t(j + 2) * w1_q_stride, w1_s + size_t(j + 2) * w1_s_stride);
            }

            __m512 acc[BS];
            for (int t = 0; t < BS; ++t) {
                acc[t] = _mm512_setzero_ps();
            }

            for (int g = 0; g < ng_lat; ++g) {
                if (g + 4 < ng_lat) {
                    _mm_prefetch(reinterpret_cast<const char*>(q_row + size_t(g + 4) * 16), _MM_HINT_T0);
                }
                __m512 w0, w1, vscale;
                decode_mxfp4_group_avx512(q_row + size_t(g) * 16, s_row[g], lut256, mask0f, w0, w1, vscale);
                const __m512 ws0 = _mm512_mul_ps(w0, vscale);
                const __m512 ws1 = _mm512_mul_ps(w1, vscale);
                const size_t x_off = size_t(g) * 32;
                for (int t = 0; t < BS; ++t) {
                    const float* xt = x_strip + size_t(t) * size_t(latent_dim) + x_off;
                    acc[t] = _mm512_fmadd_ps(ws0, _mm512_loadu_ps(xt), acc[t]);
                    acc[t] = _mm512_fmadd_ps(ws1, _mm512_loadu_ps(xt + 16), acc[t]);
                }
            }

            const int j_loc = j - j_tile;
            for (int t = 0; t < BS; ++t) {
                const float v = _mm512_reduce_add_ps(acc[t]);
                h_tile[t][j_loc] = clamped_relu2_cpu(v, clamp_scale);
            }
        }

        // 2. Build joint non-zero 32-group + 16-half-block list over h_tile[0..BS-1].
        int n_active = 0;
        for (int g_loc = 0; g_loc < tile_ng; ++g_loc) {
            const size_t off = size_t(g_loc) * 32;
            __mmask16 m0 = 0;
            __mmask16 m1 = 0;
            for (int t = 0; t < BS; ++t) {
                if (tok_w[t] == 0.0f) {
                    continue;
                }
                const __m512 h0 = _mm512_load_ps(&h_tile[t][off]);
                const __m512 h1 = _mm512_load_ps(&h_tile[t][off + 16]);
                if (use_thresh) {
                    m0 |= _mm512_cmp_ps_mask(_mm512_and_ps(h0, abs_mask), vthresh, _CMP_GT_OQ);
                    m1 |= _mm512_cmp_ps_mask(_mm512_and_ps(h1, abs_mask), vthresh, _CMP_GT_OQ);
                } else {
                    m0 |= _mm512_cmp_ps_mask(h0, zero, _CMP_NEQ_UQ);
                    m1 |= _mm512_cmp_ps_mask(h1, zero, _CMP_NEQ_UQ);
                }
            }
            const int hm = (m0 != 0 ? 1 : 0) | (m1 != 0 ? 2 : 0);
            if (hm != 0) {
                active_g_local_packed[n_active] = (g_loc << 2) | hm;
                active_g_global[n_active] = g_tile_base + g_loc;
                ++n_active;
            }
        }

        if (n_active == 0) {
            continue;
        }

        // 3. W2 weighted accumulation across all BS tokens, loading active w2 groups/halves once.
        for (int d = 0; d < latent_dim; ++d) {
            const uint8_t* q_row = w2_q + size_t(d) * w2_q_stride;
            const uint8_t* s_row = w2_s + size_t(d) * w2_s_stride;
            if (d + 1 < latent_dim) {
                const int g0 = active_g_global[0];
                _mm_prefetch(reinterpret_cast<const char*>(w2_q + size_t(d + 1) * w2_q_stride + size_t(g0) * 16), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w2_s + size_t(d + 1) * w2_s_stride + size_t(g0)), _MM_HINT_T0);
            }

            __m512 acc[BS];
            for (int t = 0; t < BS; ++t) {
                acc[t] = _mm512_setzero_ps();
            }

            for (int k = 0; k < n_active; ++k) {
                if (k + 4 < n_active) {
                    const int g_pf = active_g_global[k + 4];
                    _mm_prefetch(reinterpret_cast<const char*>(q_row + size_t(g_pf) * 16), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(s_row + size_t(g_pf)), _MM_HINT_T0);
                }
                const int g_glob = active_g_global[k];
                const int packed_loc = active_g_local_packed[k];
                const int hm = packed_loc & 3;
                const size_t h_off = size_t(packed_loc >> 2) * 32;
                const uint8_t* qg = q_row + size_t(g_glob) * 16;
                const __m512 vscale = _mm512_set1_ps(cpu_ue8m0_to_f32(s_row[g_glob]) * 0.5f);

                if (hm == 3) {
                    __m512 w0, w1, vs_unused;
                    decode_mxfp4_group_avx512(qg, s_row[g_glob], lut256, mask0f, w0, w1, vs_unused);
                    const __m512 ws0 = _mm512_mul_ps(w0, vscale);
                    const __m512 ws1 = _mm512_mul_ps(w1, vscale);
                    for (int t = 0; t < BS; ++t) {
                        acc[t] = _mm512_fmadd_ps(ws0, _mm512_load_ps(&h_tile[t][h_off]), acc[t]);
                        acc[t] = _mm512_fmadd_ps(ws1, _mm512_load_ps(&h_tile[t][h_off + 16]), acc[t]);
                    }
                } else if (hm == 1) {
                    const __m512 w0 = decode_mxfp4_half_avx512(qg, lut128, mask0f);
                    const __m512 ws0 = _mm512_mul_ps(w0, vscale);
                    for (int t = 0; t < BS; ++t) {
                        acc[t] = _mm512_fmadd_ps(ws0, _mm512_load_ps(&h_tile[t][h_off]), acc[t]);
                    }
                } else {
                    const __m512 w1 = decode_mxfp4_half_avx512(qg + 8, lut128, mask0f);
                    const __m512 ws1 = _mm512_mul_ps(w1, vscale);
                    for (int t = 0; t < BS; ++t) {
                        acc[t] = _mm512_fmadd_ps(ws1, _mm512_load_ps(&h_tile[t][h_off + 16]), acc[t]);
                    }
                }
            }

            for (int t = 0; t < BS; ++t) {
                if (tok_w[t] != 0.0f) {
                    out_strip[size_t(t) * size_t(latent_dim) + d] += tok_w[t] * _mm512_reduce_add_ps(acc[t]);
                }
            }
        }
    }
}

NEMOCHONK_AVX512_TARGET void mxfp4_moe_expert_batch_avx512(
    const uint8_t* w1_q,
    const uint8_t* w1_s,
    const uint8_t* w2_q,
    const uint8_t* w2_s,
    const float* x_latent_batch,
    const float* weights,
    int M,
    int latent_dim,
    int hidden_dim,
    int hidden_begin,
    int hidden_end,
    float clamp_scale,
    float* out_batch,
    float act_zero_thresh) noexcept
{
    for (int m0 = 0; m0 < M; m0 += kBatchStripMax) {
        const int bs = std::min(kBatchStripMax, M - m0);
        const float* x_strip = x_latent_batch + size_t(m0) * size_t(latent_dim);
        const float* w_strip = weights ? (weights + m0) : nullptr;
        float* out_strip = out_batch + size_t(m0) * size_t(latent_dim);
        switch (bs) {
            case 4:
                mxfp4_moe_expert_strip_avx512<4>(
                    w1_q, w1_s, w2_q, w2_s, x_strip, w_strip, latent_dim, hidden_dim,
                    hidden_begin, hidden_end, clamp_scale, out_strip, act_zero_thresh);
                break;
            case 3:
                mxfp4_moe_expert_strip_avx512<3>(
                    w1_q, w1_s, w2_q, w2_s, x_strip, w_strip, latent_dim, hidden_dim,
                    hidden_begin, hidden_end, clamp_scale, out_strip, act_zero_thresh);
                break;
            case 2:
                mxfp4_moe_expert_strip_avx512<2>(
                    w1_q, w1_s, w2_q, w2_s, x_strip, w_strip, latent_dim, hidden_dim,
                    hidden_begin, hidden_end, clamp_scale, out_strip, act_zero_thresh);
                break;
            default:
                mxfp4_moe_expert_strip_avx512<1>(
                    w1_q, w1_s, w2_q, w2_s, x_strip, w_strip, latent_dim, hidden_dim,
                    hidden_begin, hidden_end, clamp_scale, out_strip, act_zero_thresh);
                break;
        }
    }
}

#endif // NEMOCHONK_HAS_X86_AVX512_TARGET

void mxfp4_moe_w2_accum_range_scalar(
    const uint8_t* w2_q,
    const uint8_t* w2_s,
    const float* h_full,
    int hidden_dim,
    int g_full_begin,
    int g_full_end,
    int r0,
    int r1,
    int out_row_begin,
    int out_row_end,
    float weight,
    float* out_accum,
    float act_zero_thresh) noexcept
{
    const size_t q_stride = size_t(hidden_dim >> 1);
    const size_t s_stride = size_t(hidden_dim >> 5);
    const int n_full = std::max(0, g_full_end - g_full_begin);

    int stack_active[kStackBlockCap];
    std::vector<int> heap_active;
    int* active_blocks = stack_active;
    if (n_full > kStackBlockCap) {
        heap_active.resize(size_t(n_full));
        active_blocks = heap_active.data();
    }
    const int n_active = (n_full > 0)
        ? collect_nonzero_blocks_scalar(h_full, g_full_begin, g_full_end, active_blocks, act_zero_thresh)
        : 0;

    const bool has_single_partial = (g_full_begin > g_full_end);
    int left_g = -1, left_i0 = 0, left_i1 = 0;
    int right_g = -1, right_i0 = 0, right_i1 = 0;
    if (has_single_partial) {
        const int g = r0 >> 5;
        const int g_base = g << 5;
        left_g = g;
        left_i0 = r0 - g_base;
        left_i1 = r1 - g_base;
    } else {
        if (r0 < g_full_begin * 32) {
            const int g = r0 >> 5;
            left_g = g;
            left_i0 = r0 - (g << 5);
            left_i1 = 32;
        }
        if (g_full_end * 32 < r1) {
            const int g = g_full_end;
            right_g = g;
            right_i0 = 0;
            right_i1 = r1 - (g << 5);
        }
    }

    for (int d = out_row_begin; d < out_row_end; ++d) {
        const uint8_t* q_row = w2_q + size_t(d) * q_stride;
        const uint8_t* s_row = w2_s + size_t(d) * s_stride;
        float dot = (n_active > 0)
            ? mxfp4_vec_dot_active_blocks_scalar(q_row, s_row, h_full, active_blocks, n_active)
            : 0.0f;
        if (left_g >= 0) {
            dot += mxfp4_partial_block_dot_scalar(q_row, s_row, h_full, left_g, left_i0, left_i1, act_zero_thresh);
        }
        if (right_g >= 0) {
            dot += mxfp4_partial_block_dot_scalar(q_row, s_row, h_full, right_g, right_i0, right_i1, act_zero_thresh);
        }
        out_accum[d] += weight * dot;
    }
}

} // namespace

float nemochonk_cpu_w2_act_thresh_env() noexcept {
    static const float thresh = []() {
        const char* s = hf::env::get("NEFON_NEMOCHONK_W2_ACT_THRESH");
        if (!s || !*s) {
            return 0.0f;
        }
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v) || v < 0.0f) {
            return 0.0f;
        }
        return v;
    }();
    return thresh;
}

bool has_avx512_mxfp4() noexcept {
#if NEMOCHONK_HAS_X86_AVX512_TARGET
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__amd64__))
    static const bool supported =
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl");
    return supported;
#else
    return true;
#endif
#else
    return false;
#endif
}

float mxfp4_vec_dot_scalar(
    const uint8_t* w_q_row,
    const uint8_t* w_s_row,
    const float* x,
    int K) noexcept
{
    if (K <= 0) return 0.0f;
    const int ng = K >> 5;
    float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        total += mxfp4_group_dot_scalar(
            w_q_row + size_t(g) * 16,
            w_s_row[g],
            x + size_t(g) * 32);
    }
    return total;
}

float mxfp4_vec_dot_avx512(
    const uint8_t* w_q_row,
    const uint8_t* w_s_row,
    const float* x,
    int K) noexcept
{
    if (K <= 0) return 0.0f;
#if NEMOCHONK_HAS_X86_AVX512_TARGET
    if ((K & 31) == 0 && has_avx512_mxfp4()) {
        return mxfp4_vec_dot_avx512_impl(w_q_row, w_s_row, x, K);
    }
#endif
    return mxfp4_vec_dot_scalar(w_q_row, w_s_row, x, K);
}

void mxfp4_gemv_scalar(
    const uint8_t* W_q,
    const uint8_t* W_s,
    const float* x,
    float* y,
    int N,
    int K) noexcept
{
    if (N <= 0 || K <= 0) return;
    const size_t q_stride = size_t(K >> 1);
    const size_t s_stride = size_t(K >> 5);
    for (int n = 0; n < N; ++n) {
        y[n] = mxfp4_vec_dot_scalar(
            W_q + size_t(n) * q_stride,
            W_s + size_t(n) * s_stride,
            x, K);
    }
}

void mxfp4_gemv_avx512(
    const uint8_t* W_q,
    const uint8_t* W_s,
    const float* x,
    float* y,
    int N,
    int K) noexcept
{
    if (N <= 0 || K <= 0) return;
#if NEMOCHONK_HAS_X86_AVX512_TARGET
    if ((K & 31) == 0 && has_avx512_mxfp4()) {
        mxfp4_gemv_avx512_impl(W_q, W_s, x, y, N, K);
        return;
    }
#endif
    mxfp4_gemv_scalar(W_q, W_s, x, y, N, K);
}

void mxfp4_gemv_cpu(
    const uint8_t* W_q,
    const uint8_t* W_s,
    const float* x,
    float* y,
    int N,
    int K) noexcept
{
    if (has_avx512_mxfp4()) {
        mxfp4_gemv_avx512(W_q, W_s, x, y, N, K);
    } else {
        mxfp4_gemv_scalar(W_q, W_s, x, y, N, K);
    }
}

void mxfp4_moe_w1_clamped_relu2_rows_cpu(
    const uint8_t* w1_q,
    const uint8_t* w1_s,
    const float* x,
    float* inter_out,
    int j0,
    int j1,
    int L,
    float clamp_scale) noexcept
{
    mxfp4_moe_w1_clamped_relu2_tile_cpu(
        w1_q, w1_s, x, L, j0, j1, clamp_scale, inter_out);
}

void mxfp4_moe_w2_accum_rows_cpu(
    const uint8_t* const* w2_q_ptrs,
    const uint8_t* const* w2_s_ptrs,
    const float* weights,
    const float* inter_all,
    int num_experts,
    float* y_out,
    int d0,
    int d1,
    int L,
    int FF,
    float act_zero_thresh) noexcept
{
    if (d0 >= d1 || num_experts <= 0 || L <= 0 || FF <= 0) return;
    const int d_start = std::max(0, d0);
    const int d_end = std::min(d1, L);
    if (d_start >= d_end) return;

    const float thresh = (act_zero_thresh >= 0.0f) ? act_zero_thresh : nemochonk_cpu_w2_act_thresh_env();

#if NEMOCHONK_HAS_X86_AVX512_TARGET
    if ((FF & 31) == 0 && has_avx512_mxfp4()) {
        mxfp4_moe_w2_accum_rows_avx512(
            w2_q_ptrs, w2_s_ptrs, weights, inter_all, num_experts, y_out, d_start, d_end, FF, thresh);
        return;
    }
#endif

    const int ng = FF >> 5;
    const size_t q_stride = size_t(FF >> 1);
    const size_t s_stride = size_t(FF >> 5);
    std::vector<int> expert_active(size_t(num_experts) * size_t(ng));
    std::vector<int> expert_counts(size_t(num_experts), 0);
    for (int e = 0; e < num_experts; ++e) {
        if (weights[e] == 0.0f) continue;
        const float* inter = inter_all + size_t(e) * size_t(FF);
        expert_counts[size_t(e)] = collect_nonzero_blocks_scalar(
            inter, 0, ng, expert_active.data() + size_t(e) * size_t(ng), thresh);
    }

    for (int d = d_start; d < d_end; ++d) {
        float acc = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            const int n_act = expert_counts[size_t(e)];
            if (n_act == 0) continue;
            const float* inter = inter_all + size_t(e) * size_t(FF);
            acc += weights[e] * mxfp4_vec_dot_active_blocks_scalar(
                w2_q_ptrs[e] + size_t(d) * q_stride,
                w2_s_ptrs[e] + size_t(d) * s_stride,
                inter, expert_active.data() + size_t(e) * size_t(ng), n_act);
        }
        y_out[d] = acc;
    }
}

void mxfp4_moe_w1_clamped_relu2_tile_cpu(
    const uint8_t* w1_q,
    const uint8_t* w1_s,
    const float* x_latent,
    int latent_dim,
    int row_begin,
    int row_end,
    float clamp_scale,
    float* h_tile_out) noexcept
{
    const int j0 = std::max(0, row_begin);
    if (j0 >= row_end || latent_dim <= 0) return;

#if NEMOCHONK_HAS_X86_AVX512_TARGET
    if ((latent_dim & 31) == 0 && has_avx512_mxfp4()) {
        mxfp4_moe_w1_tile_avx512(
            w1_q, w1_s, x_latent, latent_dim, j0, row_end, clamp_scale, h_tile_out);
        return;
    }
#endif

    const size_t q_stride = size_t(latent_dim >> 1);
    const size_t s_stride = size_t(latent_dim >> 5);
    for (int j = j0; j < row_end; ++j) {
        const float v = mxfp4_vec_dot_scalar(
            w1_q + size_t(j) * q_stride,
            w1_s + size_t(j) * s_stride,
            x_latent, latent_dim);
        h_tile_out[j] = clamped_relu2_cpu(v, clamp_scale);
    }
}

void mxfp4_moe_w2_accum_tile_cpu(
    const uint8_t* w2_q,
    const uint8_t* w2_s,
    const float* h_full,
    int hidden_dim,
    int out_row_begin,
    int out_row_end,
    float weight,
    float* out_accum_tile,
    float act_zero_thresh) noexcept
{
    const int d0 = std::max(0, out_row_begin);
    if (d0 >= out_row_end || hidden_dim <= 0 || weight == 0.0f) return;

    const float thresh = (act_zero_thresh >= 0.0f) ? act_zero_thresh : nemochonk_cpu_w2_act_thresh_env();
    const int ng = hidden_dim >> 5;
#if NEMOCHONK_HAS_X86_AVX512_TARGET
    if ((hidden_dim & 31) == 0 && has_avx512_mxfp4()) {
        mxfp4_moe_w2_accum_range_avx512(
            w2_q, w2_s, h_full, hidden_dim,
            0, ng, 0, hidden_dim,
            d0, out_row_end, weight, out_accum_tile, thresh);
        return;
    }
#endif
    mxfp4_moe_w2_accum_range_scalar(
        w2_q, w2_s, h_full, hidden_dim,
        0, ng, 0, hidden_dim,
        d0, out_row_end, weight, out_accum_tile, thresh);
}

void mxfp4_moe_expert_tile_cpu(
    const uint8_t* w1_q,
    const uint8_t* w1_s,
    const uint8_t* w2_q,
    const uint8_t* w2_s,
    const float* x_latent,
    int latent_dim,
    int hidden_dim,
    float clamp_scale,
    float weight,
    int row_begin,
    int row_end,
    float* h_buf,
    float* out_accum,
    float act_zero_thresh) noexcept
{
    const int r0 = std::max(0, row_begin);
    const int r1 = std::min(hidden_dim, row_end);
    if (r0 >= r1 || latent_dim <= 0 || hidden_dim <= 0) return;

    mxfp4_moe_w1_clamped_relu2_tile_cpu(
        w1_q, w1_s, x_latent, latent_dim, r0, r1, clamp_scale, h_buf);

    if (weight == 0.0f) return;

    const float thresh = (act_zero_thresh >= 0.0f) ? act_zero_thresh : nemochonk_cpu_w2_act_thresh_env();

    if (r0 == 0 && r1 == hidden_dim) {
        mxfp4_moe_w2_accum_tile_cpu(
            w2_q, w2_s, h_buf, hidden_dim, 0, latent_dim, weight, out_accum, thresh);
        return;
    }

    const int g_full_begin = (r0 + 31) >> 5;
    const int g_full_end = r1 >> 5;
#if NEMOCHONK_HAS_X86_AVX512_TARGET
    if ((hidden_dim & 31) == 0 && has_avx512_mxfp4()) {
        mxfp4_moe_w2_accum_range_avx512(
            w2_q, w2_s, h_buf, hidden_dim,
            g_full_begin, g_full_end, r0, r1,
            0, latent_dim, weight, out_accum, thresh);
        return;
    }
#endif
    mxfp4_moe_w2_accum_range_scalar(
        w2_q, w2_s, h_buf, hidden_dim,
        g_full_begin, g_full_end, r0, r1,
        0, latent_dim, weight, out_accum, thresh);
}

void mxfp4_moe_expert_batch_cpu(
    const uint8_t* w1_q,
    const uint8_t* w1_s,
    const uint8_t* w2_q,
    const uint8_t* w2_s,
    const float* x_latent_batch,
    const float* weights,
    int M,
    int latent_dim,
    int hidden_dim,
    float clamp_scale,
    float* out_batch,
    float act_zero_thresh,
    int hidden_begin,
    int hidden_end) noexcept
{
    const int r0 = std::max(0, hidden_begin);
    const int r1 = (hidden_end < 0) ? hidden_dim : std::min(hidden_dim, hidden_end);
    if (M <= 0 || latent_dim <= 0 || hidden_dim <= 0 || r0 >= r1) return;

    const float thresh = (act_zero_thresh >= 0.0f) ? act_zero_thresh : nemochonk_cpu_w2_act_thresh_env();

#if NEMOCHONK_HAS_X86_AVX512_TARGET
    if ((latent_dim & 31) == 0 && (hidden_dim & 31) == 0 &&
        (r0 & 31) == 0 && (r1 & 31) == 0 && has_avx512_mxfp4()) {
        mxfp4_moe_expert_batch_avx512(
            w1_q, w1_s, w2_q, w2_s, x_latent_batch, weights,
            M, latent_dim, hidden_dim, r0, r1, clamp_scale, out_batch, thresh);
        return;
    }
#endif

    std::vector<float> h_buf(static_cast<size_t>(hidden_dim));
    for (int m = 0; m < M; ++m) {
        const float w = weights ? weights[m] : 1.0f;
        if (w == 0.0f) continue;
        const float* x = x_latent_batch + size_t(m) * size_t(latent_dim);
        float* out = out_batch + size_t(m) * size_t(latent_dim);
        mxfp4_moe_expert_tile_cpu(
            w1_q, w1_s, w2_q, w2_s, x, latent_dim, hidden_dim,
            clamp_scale, w, r0, r1, h_buf.data(), out, thresh);
    }
}

} // namespace nemochonk
} // namespace hf
