#include "kernel_contract.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"

#include <cmath>
#include <type_traits>

namespace hf {

// ============================================================================
// 1. EXL3-4bpw Tail-Biting Ring Dequantization (16 heads x 128 D, mul1 codebook)
//    Bit-exact match with ExLlamaV3 ngram_codec.py & ngram.cu!
//    1 block (128 threads) per unique packed row -> 1 thread per output dim i in 0..127.
// ============================================================================
__global__ __launch_bounds__(128)
void ngram_dequant_mul1_kernel(
    const int16_t* __restrict__ packed_rows, // [U, 33] int16
    const int32_t* __restrict__ row_heads,   // [U] int32 (0..15)
    const half* __restrict__ head_bias,      // [16, 128] fp16
    half* __restrict__ unique_out,           // [U, 128] fp16
    int num_unique
) {
    const int u = blockIdx.x;
    if (u >= num_unique) return;
    const int i = threadIdx.x; // 0..127

    __shared__ uint16_t s_words[32];
    __shared__ float s_scale;
    __shared__ int s_head;

    const uint16_t* row = reinterpret_cast<const uint16_t*>(packed_rows + static_cast<size_t>(u) * ModelConfig::PLE_ROW_WORDS);
    if (i == 0) {
        s_scale = __half2float(__ushort_as_half(row[0]));
        s_head = row_heads[u];
    }
    if (i < 32) {
        s_words[i] = row[1 + i];
    }
    __syncthreads();

    // Extract 4-bit symbol at ring position pos (mod 128)
    auto sym_at = [&](int pos) -> uint32_t {
        int p = pos & 127;
        uint16_t w = s_words[p >> 2];
        return (static_cast<uint32_t>(w) >> ((p & 3) * 4)) & 0xFu;
    };

    // State i stacks symbols of i, i-1, i-2, i-3 from bit 0 up (K=4)
    uint32_t state = sym_at(i)
                   | (sym_at(i - 1) << 4)
                   | (sym_at(i - 2) << 8)
                   | (sym_at(i - 3) << 12);

    float val = __half2float(decode_mul1_1(state)) * s_scale
              + __half2float(head_bias[s_head * 128 + i]);
    unique_out[static_cast<size_t>(u) * 128 + i] = __float2half(val);
}

// Gather unique decoded rows -> contiguous emb [M, 2048] fp16 via inverse map [M, 16]
__global__ __launch_bounds__(256)
void ngram_gather_emb_kernel(
    const half* __restrict__ unique_rows, // [U, 128]
    const int32_t* __restrict__ inv_map,  // [M, 16]
    half* __restrict__ emb_out,           // [M, 2048]
    int M
) {
    const int total = M * ModelConfig::PLE_EMBED_DIM;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int m = idx / ModelConfig::PLE_EMBED_DIM;
    const int rem = idx - m * ModelConfig::PLE_EMBED_DIM;
    const int h = rem >> 7;   // 0..15
    const int d = rem & 127;  // 0..127
    const int u = inv_map[m * 16 + h];
    emb_out[idx] = unique_rows[static_cast<size_t>(u) * 128 + d];
}

// ============================================================================
// 2. Fused PLE Gate + Norm + Dilated Conv1d + In-Place Stream Update
//    Mirrors ExLlamaV3 ple.cu exactly:
//      key    = norm_key(emb @ key_w^T)     [M, 4, 2048] fp32
//      query  = norm_query(streams)         [M, 4, 2048] fp32
//      gate   = per-stream dot(key, query)  [M, 4] fp32
//      gated  = sigmoid(signed_sqrt(gate / sqrt(2048))) * (emb @ value_w^T)  [M, 4, 2048] fp32
//      normed = norm_conv(gated)            [M, 4, 2048] fp16
//      conv   = silu(depthwise_conv1d(cat(conv_state, normed), k=4, dil=3))
//      streams += gated + conv
// ============================================================================

// Step 2a: Grouped RMSNorm on key [M, 4, 2048] & query (streams) [M, 4, 2048] + per-stream dot -> gate_alpha [M, 4]
template <typename KeyT = float>
__global__ __launch_bounds__(256)
void ple_norm_dot_gate_kernel(
    const KeyT* __restrict__ key_raw,      // [M, 4, 2048] fp32 or fp16
    const float* __restrict__ streams,     // [M, 4, 2048] fp32
    const float* __restrict__ norm_key_p1, // [4, 2048] fp32
    const float* __restrict__ norm_q_p1,   // [4, 2048] fp32
    float* __restrict__ gate_alpha,        // [M, 4] fp32 = sigmoid(ss(dot * scale))
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    const size_t base = (static_cast<size_t>(m) * 4 + h) * D + d0;
    const size_t wbase = static_cast<size_t>(h) * D + d0;

    float4 k0, k1;
    if constexpr (std::is_same_v<KeyT, half>) {
        uint4 kv = *reinterpret_cast<const uint4*>(key_raw + base);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&kv.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&kv.w));
        k0 = make_float4(f0.x, f0.y, f1.x, f1.y);
        k1 = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        k0 = *reinterpret_cast<const float4*>(key_raw + base);
        k1 = *reinterpret_cast<const float4*>(key_raw + base + 4);
    }
    float4 q0 = *reinterpret_cast<const float4*>(streams + base);
    float4 q1 = *reinterpret_cast<const float4*>(streams + base + 4);

    float ksq = k0.x*k0.x + k0.y*k0.y + k0.z*k0.z + k0.w*k0.w
              + k1.x*k1.x + k1.y*k1.y + k1.z*k1.z + k1.w*k1.w;
    float qsq = q0.x*q0.x + q0.y*q0.y + q0.z*q0.z + q0.w*q0.w
              + q1.x*q1.x + q1.y*q1.y + q1.z*q1.z + q1.w*q1.w;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ksq += __shfl_down_sync(0xFFFFFFFFu, ksq, off);
        qsq += __shfl_down_sync(0xFFFFFFFFu, qsq, off);
    }
    __shared__ float s_k[8], s_q[8], s_dot[8];
    if ((tid & 31) == 0) {
        s_k[tid >> 5] = ksq;
        s_q[tid >> 5] = qsq;
    }
    __syncthreads();
    if (tid == 0) {
        float kt = 0.0f, qt = 0.0f;
        for (int i = 0; i < 8; ++i) { kt += s_k[i]; qt += s_q[i]; }
        s_k[0] = rsqrtf(kt / float(D) + ModelConfig::RMS_NORM_EPS);
        s_q[0] = rsqrtf(qt / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    const float inv_k = s_k[0];
    const float inv_q = s_q[0];
    float4 wk0 = *reinterpret_cast<const float4*>(norm_key_p1 + wbase);
    float4 wk1 = *reinterpret_cast<const float4*>(norm_key_p1 + wbase + 4);
    float4 wq0 = *reinterpret_cast<const float4*>(norm_q_p1 + wbase);
    float4 wq1 = *reinterpret_cast<const float4*>(norm_q_p1 + wbase + 4);

    float dot = (k0.x * inv_k * wk0.x) * (q0.x * inv_q * wq0.x)
              + (k0.y * inv_k * wk0.y) * (q0.y * inv_q * wq0.y)
              + (k0.z * inv_k * wk0.z) * (q0.z * inv_q * wq0.z)
              + (k0.w * inv_k * wk0.w) * (q0.w * inv_q * wq0.w)
              + (k1.x * inv_k * wk1.x) * (q1.x * inv_q * wq1.x)
              + (k1.y * inv_k * wk1.y) * (q1.y * inv_q * wq1.y)
              + (k1.z * inv_k * wk1.z) * (q1.z * inv_q * wq1.z)
              + (k1.w * inv_k * wk1.w) * (q1.w * inv_q * wq1.w);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    if ((tid & 31) == 0) s_dot[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float dt = 0.0f;
        for (int i = 0; i < 8; ++i) dt += s_dot[i];
        float g = dt * (1.0f / sqrtf(float(D)));
        float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
        float ss = (g > 0.0f) ? a : ((g < 0.0f) ? -a : 0.0f);
        gate_alpha[m * 4 + h] = 1.0f / (1.0f + expf(-ss));
    }
}

// Step 2b: Broadcast gated = alpha[m, h] * value[m, d] (fp32) + grouped RMSNorm -> normed_conv [M, 8192] (fp16)
template <typename ValT = float>
__global__ __launch_bounds__(256)
void ple_gate_and_conv_norm_kernel(
    const float* __restrict__ gate_alpha,    // [M, 4]
    const ValT* __restrict__ val_raw,        // [M, 2048] fp32 or fp16
    const float* __restrict__ norm_conv_p1,  // [4, 2048]
    float* __restrict__ gated_f32,           // [M, 4, 2048]
    half* __restrict__ normed_conv_f16,      // [M, 8192]
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    const float alpha = gate_alpha[m * 4 + h];
    float4 v0, v1;
    if constexpr (std::is_same_v<ValT, half>) {
        uint4 vv = *reinterpret_cast<const uint4*>(val_raw + static_cast<size_t>(m) * D + d0);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&vv.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&vv.w));
        v0 = make_float4(f0.x, f0.y, f1.x, f1.y);
        v1 = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        v0 = *reinterpret_cast<const float4*>(val_raw + static_cast<size_t>(m) * D + d0);
        v1 = *reinterpret_cast<const float4*>(val_raw + static_cast<size_t>(m) * D + d0 + 4);
    }
    v0.x *= alpha; v0.y *= alpha; v0.z *= alpha; v0.w *= alpha;
    v1.x *= alpha; v1.y *= alpha; v1.z *= alpha; v1.w *= alpha;

    const size_t base = (static_cast<size_t>(m) * 4 + h) * D + d0;
    *reinterpret_cast<float4*>(gated_f32 + base)     = v0;
    *reinterpret_cast<float4*>(gated_f32 + base + 4) = v1;

    float sq = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
             + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_sq[8];
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_sq[i];
        s_sq[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    const float inv = s_sq[0];
    const size_t wbase = static_cast<size_t>(h) * D + d0;
    float4 w0 = *reinterpret_cast<const float4*>(norm_conv_p1 + wbase);
    float4 w1 = *reinterpret_cast<const float4*>(norm_conv_p1 + wbase + 4);

    uint4 hv;
    half2 h0 = __floats2half2_rn(v0.x * inv * w0.x, v0.y * inv * w0.y);
    half2 h1 = __floats2half2_rn(v0.z * inv * w0.z, v0.w * inv * w0.w);
    half2 h2 = __floats2half2_rn(v1.x * inv * w1.x, v1.y * inv * w1.y);
    half2 h3 = __floats2half2_rn(v1.z * inv * w1.z, v1.w * inv * w1.w);
    hv.x = *reinterpret_cast<const uint32_t*>(&h0);
    hv.y = *reinterpret_cast<const uint32_t*>(&h1);
    hv.z = *reinterpret_cast<const uint32_t*>(&h2);
    hv.w = *reinterpret_cast<const uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(normed_conv_f16 + base) = hv;
}

// Step 2c: Dilated causal depthwise conv1d (k=4, dilation=3, state_len=9, C=8192) + SiLU + add to streams!
// Also updates conv_state_out [8192, 9] from conv_state_in [8192, 9] + normed_conv_f16 [M, 8192].
__global__ __launch_bounds__(256)
void ple_dilated_conv_add_kernel(
    const half* __restrict__ normed_conv,    // [M, 8192]
    const float* __restrict__ gated_f32,     // [M, 8192]
    const half* __restrict__ conv_w,         // [8192, 4]
    const half* __restrict__ conv_state_in,  // [8192, 9]
    half* __restrict__ conv_state_out,       // [8192, 9]
    float* __restrict__ streams_f32,         // [M, 8192] updated in-place!
    int M,
    const int32_t* __restrict__ d_branch_b_idx = nullptr
) {
    constexpr int C = ModelConfig::HC_FLAT_DIM;        // 8192
    constexpr int S = ModelConfig::PLE_CONV_STATE_LEN; // 9
    constexpr int DIL = ModelConfig::PLE_CONV_DILATION;// 3
    const int bspec    = d_branch_b_idx ? *d_branch_b_idx : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float w0 = __half2float(conv_w[c * 4 + 0]);
    const float w1 = __half2float(conv_w[c * 4 + 1]);
    const float w2 = __half2float(conv_w[c * 4 + 2]);
    const float w3 = __half2float(conv_w[c * 4 + 3]);

    float hist[S];
    #pragma unroll
    for (int i = 0; i < S; ++i) {
        hist[i] = __half2float(conv_state_in[c * S + i]);
    }

    auto read_at = [&](int pos_in_stream) -> float {
        if (pos_in_stream < S) return hist[pos_in_stream];
        return __half2float(normed_conv[static_cast<size_t>(pos_in_stream - S) * C + c]);
    };
    auto read_at_b = [&](int pos_in_stream) -> float {
        if (pos_in_stream < S) return hist[pos_in_stream];
        const int idx = pos_in_stream - S;
        const int slot = (idx <= fork_d) ? idx : (branch_b + (idx - fork_d - 1));
        return __half2float(normed_conv[static_cast<size_t>(slot) * C + c]);
    };

    for (int t = 0; t < M; ++t) {
        float y;
        if (branch_b > 0 && t >= branch_b) {
            const int cur_b = S + fork_d + 1 + (t - branch_b);
            y = w0 * read_at_b(cur_b - 3 * DIL)
              + w1 * read_at_b(cur_b - 2 * DIL)
              + w2 * read_at_b(cur_b - 1 * DIL)
              + w3 * read_at_b(cur_b);
        } else {
            const int cur = S + t;
            y = w0 * read_at(cur - 3 * DIL)
              + w1 * read_at(cur - 2 * DIL)
              + w2 * read_at(cur - 1 * DIL)
              + w3 * read_at(cur);
        }
        float silu_y = y / (1.0f + expf(-y));
        size_t off = static_cast<size_t>(t) * C + c;
        streams_f32[off] += gated_f32[off] + silu_y;
    }

    // Write trailing S=9 tokens into conv_state_out
    #pragma unroll
    for (int i = 0; i < S; ++i) {
        int src_pos = M + i; // trailing window [M .. M + S - 1] of [0 .. S + M - 1]
        half v = (src_pos < S) ? conv_state_in[c * S + src_pos]
                               : normed_conv[static_cast<size_t>(src_pos - S) * C + c];
        conv_state_out[c * S + i] = v;
    }
}

// Continuous-batching 1-token-per-request PLE dilated conv1d (k=4, dil=3, state_len=9) + SiLU + add!
// Grid: (8192 / 256, B), 256 threads/CTA. Each item m in [0..B-1] updates its own slot's ple_conv in-place.
__global__ __launch_bounds__(256)
void ple_dilated_conv_add_batch_kernel(
    const half* __restrict__ normed_conv,        // [B, 8192]
    const float* __restrict__ gated_f32,         // [B, 8192]
    const half* __restrict__ conv_w,             // [8192, 4]
    half* const* __restrict__ conv_state_ptrs,   // [B] each -> [8192, 9]
    float* __restrict__ streams_f32,             // [B, 8192] updated in-place!
    int B
) {
    constexpr int C = ModelConfig::HC_FLAT_DIM;        // 8192
    constexpr int S = ModelConfig::PLE_CONV_STATE_LEN; // 9
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (c >= C || m >= B) return;

    const float w0 = __half2float(conv_w[c * 4 + 0]);
    const float w1 = __half2float(conv_w[c * 4 + 1]);
    const float w2 = __half2float(conv_w[c * 4 + 2]);
    const float w3 = __half2float(conv_w[c * 4 + 3]);

    half* st = conv_state_ptrs[m] + c * S;
    half h[S];
    #pragma unroll
    for (int i = 0; i < S; ++i) h[i] = st[i];

    const size_t off = static_cast<size_t>(m) * C + c;
    const half xh = normed_conv[off];
    const float y = w0 * __half2float(h[0])
                  + w1 * __half2float(h[3])
                  + w2 * __half2float(h[6])
                  + w3 * __half2float(xh);
    const float silu_y = y / (1.0f + __expf(-y));
    streams_f32[off] += gated_f32[off] + silu_y;

    #pragma unroll
    for (int i = 0; i < S - 1; ++i) st[i] = h[i + 1];
    st[S - 1] = xh;
}

// 100%-Parallel 2D Dilated Conv1d + SiLU + Add for Prefill (M > 8 -> 28x faster than sequential loop!)
// When reset_per_64 == true, isolates every 64-token span with zero state (for Batched PHOTON Stage 3b!).
__global__ __launch_bounds__(256)
void ple_dilated_conv_add_prefill_kernel(
    const half* __restrict__ normed_conv,    // [M, 8192]
    const float* __restrict__ gated_f32,     // [M, 8192]
    const half* __restrict__ conv_w,         // [8192, 4]
    const half* __restrict__ conv_state_in,  // [8192, 9]
    float* __restrict__ streams_f32,         // [M, 8192] updated in-place!
    int M,
    bool reset_per_64,
    uint32_t span_reset_mask = 0xFFFFFFFFu
) {
    constexpr int C = ModelConfig::HC_FLAT_DIM;
    constexpr int S = ModelConfig::PLE_CONV_STATE_LEN; // 9
    constexpr int DIL = ModelConfig::PLE_CONV_DILATION;// 3
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= C || t >= M) return;

    const float w0 = __half2float(__ldg(conv_w + c * 4 + 0));
    const float w1 = __half2float(__ldg(conv_w + c * 4 + 1));
    const float w2 = __half2float(__ldg(conv_w + c * 4 + 2));
    const float w3 = __half2float(__ldg(conv_w + c * 4 + 3));

    int span_lo = 0;
    if (reset_per_64) {
        int ch = t >> 6;
        while (ch > 0 && ((span_reset_mask >> ch) & 1u) == 0u) --ch;
        span_lo = ch << 6;
    }
    auto rd = [&](int pos) -> float {
        if (reset_per_64) {
            if (pos < span_lo) return 0.0f;
            return __half2float(__ldg(normed_conv + static_cast<size_t>(pos) * C + c));
        }
        if (pos < 0) return __half2float(__ldg(conv_state_in + c * S + (S + pos)));
        return __half2float(__ldg(normed_conv + static_cast<size_t>(pos) * C + c));
    };

    const float y = w0 * rd(t - 3 * DIL) + w1 * rd(t - 2 * DIL) + w2 * rd(t - 1 * DIL) + w3 * rd(t);
    const float silu_y = y / (1.0f + __expf(-y));
    const size_t off = static_cast<size_t>(t) * C + c;
    streams_f32[off] += gated_f32[off] + silu_y;
}

__global__ __launch_bounds__(256)
void ple_conv_update_tail_kernel(
    const half* __restrict__ normed_conv,   // [M, 8192]
    const half* __restrict__ conv_state_in, // [8192, 9]
    half* __restrict__ conv_state_out,      // [8192, 9]
    int M
) {
    constexpr int C = ModelConfig::HC_FLAT_DIM;
    constexpr int S = ModelConfig::PLE_CONV_STATE_LEN; // 9
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    half h[S];
    #pragma unroll
    for (int i = 0; i < S; ++i) {
        const int src_pos = M + i;
        h[i] = (src_pos < S) ? conv_state_in[c * S + src_pos]
                             : normed_conv[static_cast<size_t>(src_pos - S) * C + c];
    }
    #pragma unroll
    for (int i = 0; i < S; ++i) conv_state_out[c * S + i] = h[i];
}

// ============================================================================
// PLE Per-Row Symmetric INT8 Quantization + INT8 Key/Value Projection (NEFON_PLE_PROJ_INT8)
// ============================================================================
// Portable FP16/INT8 8-element inner product matching fused_hc_rmsnorm_wht128.cu:
// HIP gfx1100 uses hardware v_dot2_f32_f16 (__builtin_amdgcn_fdot2 on _Float16x2),
// CUDA converts to FP32 FMA. No __CUDA_ARCH__ guards or ambiguous half overloads.
__device__ __forceinline__ float ple_dot8_i8_f16(uint2 w8, uint4 x8) {
    const int8_t* wb = reinterpret_cast<const int8_t*>(&w8);
#if defined(__HIP_PLATFORM_AMD__)
    using ple_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    const ple_f16x2_t w0 = {static_cast<_Float16>(wb[0]), static_cast<_Float16>(wb[1])};
    const ple_f16x2_t w1 = {static_cast<_Float16>(wb[2]), static_cast<_Float16>(wb[3])};
    const ple_f16x2_t w2 = {static_cast<_Float16>(wb[4]), static_cast<_Float16>(wb[5])};
    const ple_f16x2_t w3 = {static_cast<_Float16>(wb[6]), static_cast<_Float16>(wb[7])};
    float acc = __builtin_amdgcn_fdot2(w0, *reinterpret_cast<const ple_f16x2_t*>(&x8.x), 0.0f, false);
    acc       = __builtin_amdgcn_fdot2(w1, *reinterpret_cast<const ple_f16x2_t*>(&x8.y), acc,  false);
    acc       = __builtin_amdgcn_fdot2(w2, *reinterpret_cast<const ple_f16x2_t*>(&x8.z), acc,  false);
    return      __builtin_amdgcn_fdot2(w3, *reinterpret_cast<const ple_f16x2_t*>(&x8.w), acc,  false);
#else
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&x8.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&x8.y));
    const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&x8.z));
    const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&x8.w));
    return fmaf(static_cast<float>(wb[0]), x0.x, fmaf(static_cast<float>(wb[1]), x0.y,
           fmaf(static_cast<float>(wb[2]), x1.x, fmaf(static_cast<float>(wb[3]), x1.y,
           fmaf(static_cast<float>(wb[4]), x2.x, fmaf(static_cast<float>(wb[5]), x2.y,
           fmaf(static_cast<float>(wb[6]), x3.x, static_cast<float>(wb[7]) * x3.y)))))));
#endif
}

__device__ __forceinline__ int ple_quant_i8(float x, float scale) {
    const int q = static_cast<int>(rintf(x / scale));
    return (q > 127) ? 127 : ((q < -127) ? -127 : q);
}

// One 256-thread CTA per row: reduce row amax -> scale[r] -> symmetric INT8 clamp.
__global__ __launch_bounds__(256)
void quantize_rowwise_f16_to_i8_kernel(
    const half* __restrict__ src_f16,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scale,
    int rows,
    int cols
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const half* srow = src_f16 + static_cast<size_t>(row) * cols;

    float amax = 0.0f;
    for (int base = tid * 8; base < cols; base += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(srow + base);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        const float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        const float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
        amax = fmaxf(amax, fmaxf(m0, m1));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_amax[8];
    if (lane == 0) s_amax[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) m = fmaxf(m, s_amax[i]);
        s_amax[0] = (m > 0.0f) ? (m / 127.0f) : 1.0f;
        dst_scale[row] = s_amax[0];
    }
    __syncthreads();

    const float sc = s_amax[0];
    int8_t* drow = dst_i8 + static_cast<size_t>(row) * cols;
    for (int base = tid * 8; base < cols; base += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(srow + base);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        drow[base + 0] = static_cast<int8_t>(ple_quant_i8(f0.x, sc));
        drow[base + 1] = static_cast<int8_t>(ple_quant_i8(f0.y, sc));
        drow[base + 2] = static_cast<int8_t>(ple_quant_i8(f1.x, sc));
        drow[base + 3] = static_cast<int8_t>(ple_quant_i8(f1.y, sc));
        drow[base + 4] = static_cast<int8_t>(ple_quant_i8(f2.x, sc));
        drow[base + 5] = static_cast<int8_t>(ple_quant_i8(f2.y, sc));
        drow[base + 6] = static_cast<int8_t>(ple_quant_i8(f3.x, sc));
        drow[base + 7] = static_cast<int8_t>(ple_quant_i8(f3.y, sc));
    }
}

void quantize_rowwise_f16_to_i8(
    const half* src_f16,
    int rows,
    int cols,
    int8_t* dst_i8,
    float* dst_scale,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) return;
    if ((cols & 7) != 0) {
        throw std::runtime_error("quantize_rowwise_f16_to_i8: cols must be a multiple of 8");
    }
    quantize_rowwise_f16_to_i8_kernel<<<rows, 256, 0, stream>>>(
        src_f16, dst_i8, dst_scale, rows, cols);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void quantize_ple_proj_i8(PLEWeights& ple, StaticGpuArena& arena, cudaStream_t stream) {
    if (ple.key_proj == nullptr || ple.value_proj == nullptr) {
        throw std::runtime_error("quantize_ple_proj_i8: FP16 key_proj/value_proj must be loaded first");
    }
    constexpr int K  = ModelConfig::PLE_EMBED_DIM; // 2048
    constexpr int NK = ModelConfig::HC_FLAT_DIM;   // 8192
    constexpr int NV = ModelConfig::HIDDEN_SIZE;   // 2048
    int8_t* key_i8 = arena.alloc_typed<int8_t>(static_cast<size_t>(NK) * K, "ple.key_proj.i8");
    float*  key_sc = arena.alloc_typed<float>(NK, "ple.key_proj.i8_scale");
    int8_t* val_i8 = arena.alloc_typed<int8_t>(static_cast<size_t>(NV) * K, "ple.value_proj.i8");
    float*  val_sc = arena.alloc_typed<float>(NV, "ple.value_proj.i8_scale");
    quantize_rowwise_f16_to_i8(ple.key_proj, NK, K, key_i8, key_sc, stream);
    quantize_rowwise_f16_to_i8(ple.value_proj, NV, K, val_i8, val_sc, stream);
    ple.key_proj_i8 = key_i8;
    ple.key_proj_scale = key_sc;
    ple.value_proj_i8 = val_i8;
    ple.value_proj_scale = val_sc;
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
}

// Fused graph-safe INT8 GEMV/GEMM for PLE key_proj [8192, 2048] + value_proj [2048, 2048].
// Same warp-per-row layout as the FP16 decode kernel, with per-row scale applied once after reduction.
template <int M_FIXED>
__global__ __launch_bounds__(256)
void ple_key_val_proj_decode_i8_kernel(
    const half* __restrict__ emb_f16,            // [M, 2048]
    const int8_t* __restrict__ key_proj_i8,      // [8192, 2048]
    const float* __restrict__ key_proj_scale,    // [8192]
    const int8_t* __restrict__ value_proj_i8,    // [2048, 2048]
    const float* __restrict__ value_proj_scale,  // [2048]
    float* __restrict__ key_out,                 // [M, 8192]
    float* __restrict__ val_out                  // [M, 2048]
) {
    constexpr int K  = ModelConfig::PLE_EMBED_DIM; // 2048
    constexpr int NK = ModelConfig::HC_FLAT_DIM;   // 8192
    const int warp = threadIdx.x >> 5;             // 0..7
    const int lane = threadIdx.x & 31;             // 0..31
    const int row  = blockIdx.x * 8 + warp;        // 0..10239
    if (row >= NK + ModelConfig::HIDDEN_SIZE) return;

    const bool is_val = (row >= NK);
    const int local_row = is_val ? (row - NK) : row;
    const int8_t* w_row = (is_val ? value_proj_i8 : key_proj_i8) + static_cast<size_t>(local_row) * K;
    const float w_scale = (is_val ? value_proj_scale : key_proj_scale)[local_row];

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    #pragma unroll 2
    for (int base = 0; base < K; base += 256) {
        const int col = base + lane * 8;
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_row + col));
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                emb_f16 + static_cast<size_t>(m) * K + col));
            acc[m] += ple_dot8_i8_f16(wv, xv);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            const float scaled = v * w_scale;
            if (is_val) val_out[static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + local_row] = scaled;
            else        key_out[static_cast<size_t>(m) * NK + local_row] = scaled;
        }
    }
}

static void launch_ple_key_val_proj_decode_i8(
    const half* emb_f16,            // [M, PLE_EMBED_DIM]
    const int8_t* key_proj_i8,      // [HC_FLAT_DIM, PLE_EMBED_DIM]
    const float* key_proj_scale,    // [HC_FLAT_DIM]
    const int8_t* value_proj_i8,    // [HIDDEN_SIZE, PLE_EMBED_DIM]
    const float* value_proj_scale,  // [HIDDEN_SIZE]
    float* key_out,                 // [M, HC_FLAT_DIM]
    float* val_out,                 // [M, HIDDEN_SIZE]
    int M,
    cudaStream_t stream
) {
    const int total_rows = ModelConfig::HC_FLAT_DIM + ModelConfig::HIDDEN_SIZE; // 10,240
    // Chunk in <=8-token blocks: covers M=1 decode, M<=8 verify, and M>8 prefill with
    // 2x lower weight traffic (20 MiB INT8 vs 40 MiB FP16 per token block).
    for (int off = 0; off < M; off += 8) {
        const int mb = std::min(8, M - off);
        auto dispatch_ple_i8 = [&]<int MF>() {
            ple_key_val_proj_decode_i8_kernel<MF><<<total_rows / 8, 256, 0, stream>>>(
                emb_f16 + static_cast<size_t>(off) * ModelConfig::PLE_EMBED_DIM,
                key_proj_i8, key_proj_scale,
                value_proj_i8, value_proj_scale,
                key_out + static_cast<size_t>(off) * ModelConfig::HC_FLAT_DIM,
                val_out + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE);
        };
        switch (mb) {
            case 1: dispatch_ple_i8.template operator()<1>(); break;
            case 2: dispatch_ple_i8.template operator()<2>(); break;
            case 3: dispatch_ple_i8.template operator()<3>(); break;
            case 4: dispatch_ple_i8.template operator()<4>(); break;
            case 5: dispatch_ple_i8.template operator()<5>(); break;
            case 6: dispatch_ple_i8.template operator()<6>(); break;
            case 7: dispatch_ple_i8.template operator()<7>(); break;
            default: dispatch_ple_i8.template operator()<8>(); break;
        }
    }
}

// Fused graph-safe FP16 GEMV for PLE key_proj [8192, 2048] + value_proj [2048, 2048] (M <= 8)
// Replaces 2 cuBLAS calls so the M=1 CUDA Graph has ZERO cuBLAS dependencies!
// Grid: 10240/4 = 2560? Better: 10240/8 = 1280 CTAs (4 warps/CTA = 1 warp/row, 256 threads/CTA -> 8 rows/CTA = 1280 CTAs!)
template <int M_FIXED>
__global__ __launch_bounds__(256)
void ple_key_val_proj_decode_kernel(
    const half* __restrict__ emb_f16,    // [M, 2048]
    const half* __restrict__ key_proj,   // [8192, 2048]
    const half* __restrict__ value_proj, // [2048, 2048]
    float* __restrict__ key_out,         // [M, 8192]
    float* __restrict__ val_out          // [M, 2048]
) {
    constexpr int K = ModelConfig::PLE_EMBED_DIM; // 2048
    constexpr int NK = ModelConfig::HC_FLAT_DIM;  // 8192
    const int warp = threadIdx.x >> 5;            // 0..7
    const int lane = threadIdx.x & 31;            // 0..31
    const int row = blockIdx.x * 8 + warp;        // 0..10239
    if (row >= NK + ModelConfig::HIDDEN_SIZE) return;

    const bool is_val = (row >= NK);
    const int local_row = is_val ? (row - NK) : row;
    const half* w_row = (is_val ? value_proj : key_proj) + static_cast<size_t>(local_row) * K;

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    // 32 lanes x 8 halfs = 256 elements/iter -> 8 iterations over K=2048, exact FP32 FMA.
    // Unroll only 2 of the 8 K steps: with all 8 unrolled the scheduler keeps every
    // token's emb load in flight and M_FIXED=8 needs 256 VGPRs + 45 spills (184 B
    // private). Unroll 2 keeps the 8-token weight-load reuse at <=95 VGPRs, 0 spills.
    #pragma unroll 2
    for (int base = 0; base < K; base += 256) {
        const int col = base + lane * 8;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
        const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(emb_f16 + static_cast<size_t>(m) * K + col));
            const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
            const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
            const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
            const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
            acc[m] += x0.x*w0.x + x0.y*w0.y + x1.x*w1.x + x1.y*w1.y
                    + x2.x*w2.x + x2.y*w2.y + x3.x*w3.x + x3.y*w3.y;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            if (is_val) val_out[static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + local_row] = v;
            else        key_out[static_cast<size_t>(m) * NK + local_row] = v;
        }
    }
}

// Fused key/value projection over M tokens (one warp per output row, 8 warps/CTA).
// One helper for both the PLE forward path and the parity test hook, so the test
// exercises exactly the production dispatch.
static void launch_ple_key_val_proj_decode(
    const half* emb_f16,      // [M, PLE_EMBED_DIM]
    const half* key_proj,     // [HC_FLAT_DIM, PLE_EMBED_DIM]
    const half* value_proj,   // [HIDDEN_SIZE, PLE_EMBED_DIM]
    float* key_out,          // [M, HC_FLAT_DIM]
    float* val_out,          // [M, HIDDEN_SIZE]
    int M,
    cudaStream_t stream
) {
    const int total_rows = ModelConfig::HC_FLAT_DIM + ModelConfig::HIDDEN_SIZE; // 10,240
    for (int off = 0; off < M; off += 8) {
        const int mb = std::min(8, M - off);
        auto dispatch_ple = [&]<int MF>() {
            ple_key_val_proj_decode_kernel<MF><<<total_rows / 8, 256, 0, stream>>>(
                emb_f16 + static_cast<size_t>(off) * ModelConfig::PLE_EMBED_DIM,
                key_proj, value_proj,
                key_out + static_cast<size_t>(off) * ModelConfig::HC_FLAT_DIM,
                val_out + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE);
        };
        switch (mb) {
            case 1: dispatch_ple.template operator()<1>(); break;
            case 2: dispatch_ple.template operator()<2>(); break;
            case 3: dispatch_ple.template operator()<3>(); break;
            case 4: dispatch_ple.template operator()<4>(); break;
            case 5: dispatch_ple.template operator()<5>(); break;
            case 6: dispatch_ple.template operator()<6>(); break;
            case 7: dispatch_ple.template operator()<7>(); break;
            default: dispatch_ple.template operator()<8>(); break;
        }
    }
}

void launch_ple_engram_forward(
    float* streams_f32,
    const PLEWeights& ple,
    const int16_t* d_ngram_rows,
    const int32_t* d_ngram_heads,
    const int32_t* d_ngram_inv,
    int num_unique,
    DualSlotRecurrentState& state,
    bool speculative_verify,
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream,
    bool reset_per_64,
    uint32_t span_reset_mask,
    const int32_t* d_branch_b_idx,
    half* const* batch_ple_conv_ptrs
) {
    ScratchBumpAllocator sb(scratch, (M > 1024) ? (384ULL << 20) : (160ULL << 20));
    auto* unique_f16  = sb.alloc_typed<half>(static_cast<size_t>(num_unique) * ModelConfig::PLE_HEAD_DIM);
    auto* emb_f16     = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::PLE_EMBED_DIM);
    auto* key_f32     = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM);
    auto* val_f32     = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE);
    auto* gate_alpha  = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HC_MULT);
    auto* gated_f32   = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM);
    auto* normed_conv = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM);

    // 1. Dequant unique EXL3-4bpw ngram rings & gather into emb [M, 2048]
    ngram_dequant_mul1_kernel<<<num_unique, 128, 0, stream>>>(
        d_ngram_rows, d_ngram_heads, ple.head_bias, unique_f16, num_unique);
    int emb_n = M * ModelConfig::PLE_EMBED_DIM;
    ngram_gather_emb_kernel<<<(emb_n + 255) / 256, 256, 0, stream>>>(
        unique_f16, d_ngram_inv, emb_f16, M);

    // 2. Project key [M, 8192] = emb @ key_proj^T and value [M, 2048] = emb @ value_proj^T
    // 3. Norm key/query -> per-stream dot -> signed_sqrt gate -> gated value -> conv norm
    dim3 grid_mh(M, ModelConfig::HC_MULT);
    const bool use_ple_i8 = (ple.key_proj_i8 != nullptr && ple.key_proj_scale != nullptr &&
                             ple.value_proj_i8 != nullptr && ple.value_proj_scale != nullptr);
    if (M <= DualSlotRecurrentState::MAX_VERIFY_TOK || use_ple_i8) {
        if (use_ple_i8) {
            launch_ple_key_val_proj_decode_i8(
                emb_f16, ple.key_proj_i8, ple.key_proj_scale,
                ple.value_proj_i8, ple.value_proj_scale, key_f32, val_f32, M, stream);
        } else {
            launch_ple_key_val_proj_decode(emb_f16, ple.key_proj, ple.value_proj, key_f32, val_f32, M, stream);
        }
        ple_norm_dot_gate_kernel<float><<<grid_mh, 256, 0, stream>>>(
            key_f32, streams_f32, ple.norm_key_p1, ple.norm_query_p1, gate_alpha, M);
        ple_gate_and_conv_norm_kernel<float><<<grid_mh, 256, 0, stream>>>(
            gate_alpha, val_f32, ple.norm_conv_p1, gated_f32, normed_conv, M);
    } else {
        cublasSetStream(cublas, stream);
        float alpha = 1.0f, beta = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        // On AMD HIP, FP16 output with FP32 accumulation avoids rocBLAS's 6.8x slower F16->F32 fallback!
        half* key_f16 = reinterpret_cast<half*>(key_f32);
        half* val_f16 = reinterpret_cast<half*>(val_f32);
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     ModelConfig::HC_FLAT_DIM, M, ModelConfig::PLE_EMBED_DIM,
                     &alpha,
                     ple.key_proj, CUDA_R_16F, ModelConfig::PLE_EMBED_DIM,
                     emb_f16, CUDA_R_16F, ModelConfig::PLE_EMBED_DIM,
                     &beta,
                     key_f16, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     ModelConfig::HIDDEN_SIZE, M, ModelConfig::PLE_EMBED_DIM,
                     &alpha,
                     ple.value_proj, CUDA_R_16F, ModelConfig::PLE_EMBED_DIM,
                     emb_f16, CUDA_R_16F, ModelConfig::PLE_EMBED_DIM,
                     &beta,
                     val_f16, CUDA_R_16F, ModelConfig::HIDDEN_SIZE,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        ple_norm_dot_gate_kernel<half><<<grid_mh, 256, 0, stream>>>(
            key_f16, streams_f32, ple.norm_key_p1, ple.norm_query_p1, gate_alpha, M);
        ple_gate_and_conv_norm_kernel<half><<<grid_mh, 256, 0, stream>>>(
            gate_alpha, val_f16, ple.norm_conv_p1, gated_f32, normed_conv, M);
#else
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     ModelConfig::HC_FLAT_DIM, M, ModelConfig::PLE_EMBED_DIM,
                     &alpha,
                     ple.key_proj, CUDA_R_16F, ModelConfig::PLE_EMBED_DIM,
                     emb_f16, CUDA_R_16F, ModelConfig::PLE_EMBED_DIM,
                     &beta,
                     key_f32, CUDA_R_32F, ModelConfig::HC_FLAT_DIM,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     ModelConfig::HIDDEN_SIZE, M, ModelConfig::PLE_EMBED_DIM,
                     &alpha,
                     ple.value_proj, CUDA_R_16F, ModelConfig::PLE_EMBED_DIM,
                     emb_f16, CUDA_R_16F, ModelConfig::PLE_EMBED_DIM,
                     &beta,
                     val_f32, CUDA_R_32F, ModelConfig::HIDDEN_SIZE,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        ple_norm_dot_gate_kernel<float><<<grid_mh, 256, 0, stream>>>(
            key_f32, streams_f32, ple.norm_key_p1, ple.norm_query_p1, gate_alpha, M);
        ple_gate_and_conv_norm_kernel<float><<<grid_mh, 256, 0, stream>>>(
            gate_alpha, val_f32, ple.norm_conv_p1, gated_f32, normed_conv, M);
#endif
    }

    // Save normed_conv into replay ring during speculative verify for exact partial-accept rollback
    if (speculative_verify && M <= DualSlotRecurrentState::MAX_VERIFY_TOK) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            state.ple_replay_normed, normed_conv,
            static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM * sizeof(half),
            cudaMemcpyDeviceToDevice, stream));
    }

    // 4. Dilated conv1d (k=4, dil=3, state_len=9) + SiLU + add into streams in-place
    if (batch_ple_conv_ptrs != nullptr) {
        ple_dilated_conv_add_batch_kernel<<<dim3(ModelConfig::HC_FLAT_DIM / 256, M), 256, 0, stream>>>(
            normed_conv, gated_f32, ple.conv1d, batch_ple_conv_ptrs, streams_f32, M);
    } else {
        const half* conv_in = state.ple_conv[state.committed];
        half* conv_out = speculative_verify ? state.ple_conv[state.working] : state.ple_conv[state.committed];
        if (M > DualSlotRecurrentState::MAX_VERIFY_TOK) {
            ple_dilated_conv_add_prefill_kernel<<<dim3(ModelConfig::HC_FLAT_DIM / 256, M), 256, 0, stream>>>(
                normed_conv, gated_f32, ple.conv1d, conv_in, streams_f32, M, reset_per_64, span_reset_mask);
            if (!reset_per_64) {
                ple_conv_update_tail_kernel<<<ModelConfig::HC_FLAT_DIM / 256, 256, 0, stream>>>(
                    normed_conv, conv_in, conv_out, M);
            }
        } else {
            ple_dilated_conv_add_kernel<<<ModelConfig::HC_FLAT_DIM / 256, 256, 0, stream>>>(
                normed_conv, gated_f32, ple.conv1d, conv_in, conv_out, streams_f32, M, d_branch_b_idx);
        }
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Test-only entry point (nefon/tests/test_ple_decode_parity.cu): runs the exact
// fused PLE key/value projection dispatch used by launch_ple_engram_forward.
void test_launch_ple_key_val_proj_decode(
    const half* emb_f16,      // [M, PLE_EMBED_DIM]
    const half* key_proj,     // [HC_FLAT_DIM, PLE_EMBED_DIM]
    const half* value_proj,   // [HIDDEN_SIZE, PLE_EMBED_DIM]
    float* key_out,          // [M, HC_FLAT_DIM]
    float* val_out,          // [M, HIDDEN_SIZE]
    int M,
    cudaStream_t stream
) {
    launch_ple_key_val_proj_decode(emb_f16, key_proj, value_proj, key_out, val_out, M, stream);
}

} // namespace hf
