#pragma once
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define EP2_HD __host__ __device__ inline
#else
#define EP2_HD inline
#endif
#include "pro7_ep2_protocol.hpp"

namespace hf::pro7_sidecar {
struct Ep2Matrix {
    const uint32_t* words;
    const _Float16 *su, *sv;
    int rate2;
};
struct Ep2Expert { Ep2Matrix w1, w2; int ff; };

inline Ep2Expert ep2_view(const void* payload, const Ep2LoadExpert& e) {
    auto w1 = static_cast<const uint32_t*>(payload);
    auto u1 = reinterpret_cast<const _Float16*>(w1 + ep2_matrix_bytes(e.ff,e.bits1)/4);
    auto w2 = reinterpret_cast<const uint32_t*>(u1+Ep2L+e.ff);
    auto u2 = reinterpret_cast<const _Float16*>(w2 + ep2_matrix_bytes(e.ff,e.bits2)/4);
    return {{w1,u1,u1+Ep2L,ep2_rate2(e.bits1)},
            {w2,u2,u2+e.ff,ep2_rate2(e.bits2)},e.ff};
}

// State ends at floor((t+1)*bpw), MSB first. The predecessor wraps within one tile.
EP2_HD uint16_t ep2_state(const uint32_t* tile, int rate2, int t) {
    int end = (t+1)*rate2/2;
    int i = (end-1)/32;
    uint64_t pair = (uint64_t(tile[i ? i-1 : 4*rate2-1]) << 32) | tile[i];
    return static_cast<uint16_t>(pair >> (31-((end-1)&31)));
}
EP2_HD float ep2_mul1(uint16_t s) {
    uint32_t h = s * 0x83dcd12du;
    int raw = 1024 + (h&255) + ((h>>8)&255) + ((h>>16)&255) + (h>>24);
    return static_cast<_Float16>(raw * 0.00676727294921875f - 10.3828125f);
}

// One of four lane partials per output. mcg_codebook.cuh maps pairs
// 0/2 to k+0/k+8, pairs 4/6 to the same columns eight rows down.
EP2_HD float ep2_partial(Ep2Matrix w, const _Float16* x, int K, int N, int n, int lane) {
    int t = ((n&7)*4 + lane)*8 + ((n&8) ? 4 : 0);
    float acc = 0;
    for (int k=0; k<K; k+=16) {
        auto tile = w.words + ((k/16)*(N/16)+n/16)*4*w.rate2;
        for (int j=2; j>=0; j-=2) {
            int p = k + lane*2 + j*4;
            float a = ep2_mul1(ep2_state(tile,w.rate2,t+j));
            float b = ep2_mul1(ep2_state(tile,w.rate2,t+j+1));
            acc += a*float(x[p]) + b*float(x[p+1]);
        }
    }
    return acc;
}
EP2_HD float ep2_relu2(float v, float scale) {
    if (v<=0) return 0;
    if (scale<=0) return v*v;
#if defined(__HIP_DEVICE_COMPILE__)
    // nemochonk_quant.cuh HIP branch, without pulling CUDA/BLAS headers into sidecar
    float u = v * __builtin_amdgcn_rcpf(scale);
    if (u>40) u=40;
    float z = u*u;
    float t = scale * (u<0.0625f ? u*(1.f+z*(-0.333333333f+z*0.133333333f))
        : 1.f-2.f*__builtin_amdgcn_rcpf(__builtin_amdgcn_exp2f(u*2.8853900818f)+1.f));
#else
    float t = scale * std::tanh(v/scale);
#endif
    return t*t;
}
EP2_HD float ep2_butterfly(float self, float peer, int index, int stride) {
    return (index & stride) ? peer-self : self+peer;
}
constexpr float Ep2Norm = 0.08838834764831845f;

struct Ep2Scratch {
    _Float16 x[Ep2Routes][Ep2L], hidden[Ep2Routes][Ep2FF];
    float y[Ep2Routes][Ep2L];
};
#ifdef __HIPCC__
// Zero-initialize once in device workspace. One ordered stream per mailbox.
struct Ep2Worker {
    uint64_t completed;
    int fault;
    Ep2LayerReq req;
    Ep2LayerRsp rsp;
    Ep2Scratch tmp;
};
hipError_t enqueue_ep2_exchange(Ep2Mailbox* box, Ep2Worker* worker,
                                const Ep2Expert* table, int hot, unsigned polls, hipStream_t stream);
// Caller validates request against the sealed manifest before staging to device RAM.
hipError_t launch_ep2(const Ep2LayerReq* req, const Ep2Expert* experts,
                      Ep2Scratch* tmp, Ep2LayerRsp* rsp, hipStream_t stream);
#endif
} // namespace hf::pro7_sidecar
#undef EP2_HD
