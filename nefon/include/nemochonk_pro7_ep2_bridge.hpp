#pragma once
#include <cstdlib>
#include <cstring>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif
#include "../pro7_sidecar/pro7_ep2_protocol.hpp"

namespace hf::pro7_sidecar {
// Read once before allocation/capture. Zero disables, including malformed settings.
inline int ep2_hot_count() {
    auto on=std::getenv("NEFON_PRO7_SHORTCUT_EP2");
    if (!on || std::strcmp(on,"1")) return 0;
    auto p=std::getenv("NEFON_PRO7_EP2_K");
    if (!p) return 96;
    int k=0;
    for (; *p; ++p) {
        if (*p<'0' || *p>'9' || k>12) return 0;
        k=10*k+(*p-'0');
    }
    return k>=64 && k<=128 ? k : 0;
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline int ep2_partition(const int16_t* map, int id, float weight, float& local) {
    int slot = id>=0 && id<512 && weight!=0 ? map[id] : -1;
    local = slot<0 ? weight : 0;
    return slot;
}

#ifdef __HIPCC__
// Single replay stream per mailbox. Sticky fault invalidates the entire pass.
// Use only after platform coherency qualification. The local planner must
// omit remote rows BEFORE descriptor lookup, even for zero local weights.
struct Ep2Bridge {
    Ep2Mailbox* box;
    uint64_t* sequence; // device, initialized to 0 with both tails
    int* fault;         // device, initialized to 0; never reset on replay
    const int16_t* map; // device, [28][512]
};

static __global__ void ep2_publish(Ep2Bridge b, int layer, int m, int k, float clamp,
                                   const float* x, const int32_t* ids, const float* weights,
                                   float* local) {
    int i=threadIdx.x;
    if (*b.fault) {
        if (i<m*k) local[i]=0;
        return;
    }
    auto& r=b.box->request;
    if (!i) {
        r.ticket=++*b.sequence;
        r.opcode=Pro7Opcode::Ep2RunLayer;
        r.layer=layer;
        r.m=m;
        r.k=k;
        r.clamp=clamp;
    }
    if (i<m*k) {
        r.slot[i]=ep2_partition(b.map+layer*512,ids[i],weights[i],local[i]);
        r.weight[i]=weights[i];
    }
    for (int j=i;j<m*Ep2L;j+=blockDim.x) r.x[j/Ep2L][j%Ep2L]=x[j];
    __threadfence_system();
    __syncthreads();
    if (!i) __scoped_atomic_store_n(&b.box->cmd,*b.sequence,__ATOMIC_RELEASE,__MEMORY_SCOPE_SYSTEM);
}

static __global__ void ep2_merge(Ep2Bridge b, int m, float* out, unsigned polls) {
    __shared__ int ready;
    int i=threadIdx.x;
    auto& r=b.box->response;
    if (!i) {
        ready=0;
        if (!*b.fault) {
            for (unsigned j=0;j<polls;++j) {
                if (__scoped_atomic_load_n(&b.box->rsp,__ATOMIC_ACQUIRE,__MEMORY_SCOPE_SYSTEM)
                    == *b.sequence) {
                    ready=r.ticket==*b.sequence && r.status==Pro7Status::Ok;
                    break;
                }
            }
            if (!ready) *b.fault=1;
        }
    }
    __syncthreads();
    if (ready)
        for (int j=i;j<m*Ep2L;j+=blockDim.x) out[j]+=r.y[j/Ep2L][j%Ep2L];
}

// Host-side shape checks execute once during capture, never depend on device routes.
inline hipError_t ep2_begin(Ep2Bridge b, int layer, int m, int k, float clamp,
                             const float* x, const int32_t* ids, const float* weights,
                             float* local, hipStream_t stream) {
    if (layer<0 || layer>=28 || m<1 || m>4 || k<1 || k>10 ||
        !b.box || !b.sequence || !b.fault || !b.map || !x || !ids || !weights ||
        !local || local==weights) return hipErrorInvalidValue;
    ep2_publish<<<1,256,0,stream>>>(b,layer,m,k,clamp,x,ids,weights,local);
    return hipGetLastError();
}
inline hipError_t ep2_finish(Ep2Bridge b, int m, float* out, unsigned polls, hipStream_t stream) {
    if (m<1 || m>4 || !out || !polls || !b.box || !b.sequence || !b.fault)
        return hipErrorInvalidValue;
    ep2_merge<<<1,256,0,stream>>>(b,m,out,polls);
    return hipGetLastError();
}
#endif
} // namespace hf::pro7_sidecar
