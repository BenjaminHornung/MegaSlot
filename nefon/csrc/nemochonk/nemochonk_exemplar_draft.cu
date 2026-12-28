// Exemplar Draft Memory kernels (packet #18). Host logic and CPU reference: nemochonk_exemplar_draft.hpp.
#include "nemochonk_exemplar_draft.cuh"
#include "kernel_contract.cuh"

namespace hf::nemochonk::edm {
namespace {

constexpr int kThreads = 256;
static_assert(kThreads == kEntries && kWords % kThreads == 0);

__device__ __forceinline__ float wave_sum(float v) {
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
    return v;
}

__global__ __launch_bounds__(kThreads)
void edm_match_kernel(
    const int32_t* __restrict__ keys,       // [kWords][kEntries]
    const Meta* __restrict__ meta,
    const float* __restrict__ x,            // [kDim]
    int32_t* __restrict__ ring,             // [kRing][kWords]
    Hit* __restrict__ hits,                 // [kRing], mapped host memory
    const int32_t* __restrict__ d_kv_pos,
    int kv_pos, float tau, bool apply,
    int32_t* __restrict__ tok_io, float* __restrict__ prob_io,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    __shared__ int32_t s_q[kWords];
    __shared__ float s_f[kThreads / 32];
    __shared__ int32_t s_i[kThreads / 32];
    const int t = static_cast<int>(threadIdx.x), wave = t >> 5, lane = t & 31;
    const int row = (d_kv_pos ? *d_kv_pos : kv_pos) & (kRing - 1);

    // rms of the input: the norm in front of DH16 has a learned scale
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < kWords / kThreads; ++i) {
        const float4 v = *reinterpret_cast<const float4*>(x + (i * kThreads + t) * 4);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = wave_sum(ss);
    if (lane == 0) s_f[wave] = ss;
    __syncthreads();
    ss = wave_sum(lane < kThreads / 32 ? s_f[lane] : 0.0f);
    const float k = ss > 0.0f ? kQuant * rsqrtf(ss * (1.0f / kDim)) : 0.0f;
#pragma unroll
    for (int i = 0; i < kWords / kThreads; ++i) {
        const int w = i * kThreads + t;
        const float4 v = *reinterpret_cast<const float4*>(x + w * 4);
        auto q8 = [k](float f) { return static_cast<uint32_t>(static_cast<int>(rintf(fminf(fmaxf(f * k, -127.0f), 127.0f)))) & 255u; };
        const int32_t q = static_cast<int32_t>(q8(v.x) | (q8(v.y) << 8) | (q8(v.z) << 16) | (q8(v.w) << 24));
        s_q[w] = q;
        ring[row * kWords + w] = q;
    }
    __syncthreads();

    int32_t acc = 0;
    const int32_t* kp = keys + t;
    for (int w = 0; w < kWords; w += 4, kp += 4 * kEntries) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc = __dp4a(kp[j * kEntries], s_q[w + j], acc);
    }
    float c = meta->token[t] >= 0 ? static_cast<float>(acc) * (1.0f / (kQuant * kQuant * static_cast<float>(kDim))) : -2.0f;
    int e = t;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float oc = __shfl_xor_sync(0xFFFFFFFFu, c, d);
        const int oe = __shfl_xor_sync(0xFFFFFFFFu, e, d);
        if (oc > c || (oc == c && oe < e)) { c = oc; e = oe; }
    }
    if (lane == 0) { s_f[wave] = c; s_i[wave] = e; }
    __syncthreads();
    if (t != 0) return;
#pragma unroll
    for (int i = 1; i < kThreads / 32; ++i)
        if (s_f[i] > c || (s_f[i] == c && s_i[i] < e)) { c = s_f[i]; e = s_i[i]; }
    Hit h;
    h.entry = c > tau ? e : -1;
    h.base_token = *tok_io;
    h.cosine = c < -1.0f ? -1.0f : c;
    h.pad = 0;
    hits[row] = h;
    if (apply && h.entry >= 0 && meta->active[e] != 0) {
        *tok_io = meta->token[e];
        *prob_io = fmaxf(*prob_io, kHitProb);
    }
}

__global__ __launch_bounds__(kThreads)
void edm_insert_kernel(int32_t* __restrict__ keys, const int32_t* __restrict__ ring, int row, int entry) {
    for (int w = static_cast<int>(threadIdx.x); w < kWords; w += kThreads) keys[w * kEntries + entry] = ring[row * kWords + w];
}

}  // namespace

void launch_edm_match(const int32_t* d_keys, const Meta* d_meta, const float* d_x, int32_t* d_ring, Hit* d_hits,
                      const int32_t* d_kv_pos, int kv_pos, float tau, bool apply,
                      int32_t* d_tok_io, float* d_prob_io, const int32_t* d_early_stop, cudaStream_t stream) {
    edm_match_kernel<<<1, kThreads, 0, stream>>>(d_keys, d_meta, d_x, d_ring, d_hits, d_kv_pos, kv_pos, tau, apply,
                                                d_tok_io, d_prob_io, d_early_stop);
}

void launch_edm_insert(int32_t* d_keys, const int32_t* d_ring, int row, int entry, cudaStream_t stream) {
    edm_insert_kernel<<<1, kThreads, 0, stream>>>(d_keys, d_ring, row & (kRing - 1), entry);
}

}  // namespace hf::nemochonk::edm
