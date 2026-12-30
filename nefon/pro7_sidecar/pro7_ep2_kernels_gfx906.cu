#include "pro7_ep2_kernels_gfx906.hpp"

namespace hf::pro7_sidecar {
namespace {
// A finite, pre-enqueued exchange avoids a device-side child launch or a
// persistent grid barrier. After timeout both processes must retire the box.
__global__ void receive(Ep2Mailbox* box, Ep2Worker* w, int hot, unsigned polls) {
    __shared__ int ready;
    int i=threadIdx.x;
    if (!i) {
        ready=0;
        if (!w->fault) {
            for (unsigned j=0;j<polls;++j) {
                if (__scoped_atomic_load_n(&box->cmd,__ATOMIC_ACQUIRE,__MEMORY_SCOPE_SYSTEM)
                    == w->completed+1) {
                    ready=1;
                    break;
                }
            }
        }
        if (!ready) {
            w->fault=1;
            w->req.m=0;
        }
    }
    __syncthreads();
    if (!ready) return;
    auto& r=w->req;
    auto& src=box->request;
    if (!i) {
        r.ticket=src.ticket;
        r.opcode=src.opcode;
        r.layer=src.layer;
        r.m=src.m;
        r.k=src.k;
        r.clamp=src.clamp;
    }
    __syncthreads();
    if (i<Ep2Routes && i<r.m*int64_t(r.k)) {
        r.slot[i]=src.slot[i];
        r.weight[i]=src.weight[i];
    }
    for (int j=i;j<4*Ep2L && j<r.m*Ep2L;j+=blockDim.x)
        r.x[j/Ep2L][j%Ep2L]=src.x[j/Ep2L][j%Ep2L];
    __syncthreads();
    if (!i && (r.ticket!=w->completed+1 || !Ep2Manifest::valid_request(r,hot))) {
        w->fault=1;
        r.m=0;
    }
}

__global__ void reply(Ep2Mailbox* box, Ep2Worker* w) {
    if (w->fault) return;
    int i=threadIdx.x;
    if (!i) {
        box->response.ticket=w->rsp.ticket;
        box->response.status=w->rsp.status;
        w->completed=w->rsp.ticket;
    }
    for (int j=i;j<w->req.m*Ep2L;j+=blockDim.x)
        box->response.y[j/Ep2L][j%Ep2L]=w->rsp.y[j/Ep2L][j%Ep2L];
    __threadfence_system();
    __syncthreads();
    if (!i) __scoped_atomic_store_n(&box->rsp,w->completed,__ATOMIC_RELEASE,__MEMORY_SCOPE_SYSTEM);
}

// Exactly 128 cooperating lanes. Read each stage completely before overwriting LDS.
__device__ float rotate(float v, float* s, int i) {
    for (int d=1; d<128; d*=2) {
        if (threadIdx.x<128) s[i] = v;
        __syncthreads();
        if (threadIdx.x<128) v = ep2_butterfly(v,s[i^d],i,d);
        __syncthreads();
    }
    return v*Ep2Norm;
}

__global__ void prepare(const Ep2LayerReq* r, const Ep2Expert* table, Ep2Scratch* tmp) {
    int b = blockIdx.y, i = threadIdx.x, n = blockIdx.x*128+i;
    if (b>=r->m*r->k || r->slot[b]<0) return;
    __shared__ float s[128];
    float v = r->x[b/r->k][n]*float(table[r->slot[b]].w1.su[n]);
    tmp->x[b][n] = static_cast<_Float16>(rotate(v,s,i));
}

template<bool Up>
__global__ void project(const Ep2LayerReq* r, const Ep2Expert* table, Ep2Scratch* tmp) {
    int b = blockIdx.y, tid = threadIdx.x;
    if (b>=r->m*r->k || r->slot[b]<0) return;
    const auto& e = table[r->slot[b]];
    int K = Up ? Ep2L : e.ff, N = Up ? e.ff : Ep2L;
    int base = blockIdx.x*128;
    if (base>=N) return;
    auto w = Up ? e.w1 : e.w2;
    const _Float16* x = Up ? tmp->x[b] : tmp->hidden[b];
    float v = ep2_partial(w,x,K,N,base+tid/4,tid%4);
    v += __shfl_xor(v,1,64);
    v += __shfl_xor(v,2,64);
    __shared__ float rows[128], s[128];
    if (tid%4==0) rows[tid/4]=v;
    __syncthreads();
    // All 512 threads must reach every barrier in rotate.
    int i=tid%128, n=base+i;
    v = tid<128 ? rows[i] : 0;
    v = rotate(v,s,i);
    if (tid<128) {
        v = v*float(w.sv[n]);
        if constexpr (Up) v = ep2_relu2(v,r->clamp)*float(e.w2.su[n]);
        else tmp->y[b][n]=v;
    }
    if constexpr (Up) {
        v = rotate(v,s,i);
        if (tid<128) tmp->hidden[b][n]=static_cast<_Float16>(v);
    }
}

__global__ void collect(const Ep2LayerReq* r, const Ep2Scratch* tmp, Ep2LayerRsp* out) {
    int m=blockIdx.y, n=blockIdx.x*128+threadIdx.x;
    if (m>=r->m) return;
    float sum=0;
    for (int j=0; j<r->k; ++j) {
        int b=m*r->k+j;
        if (r->slot[b]>=0) sum=fmaf(tmp->y[b][n],r->weight[b],sum);
    }
    out->y[m][n]=sum;
    if (!m && !n) {
        out->ticket=r->ticket;
        out->status=Pro7Status::Ok;
    }
}
} // namespace

hipError_t launch_ep2(const Ep2LayerReq* r, const Ep2Expert* table,
                      Ep2Scratch* tmp, Ep2LayerRsp* out, hipStream_t stream) {
    if (!r || !table || !tmp || !out) return hipErrorInvalidValue;
    prepare<<<dim3(Ep2L/128,Ep2Routes),128,0,stream>>>(r,table,tmp);
    if (auto err=hipGetLastError()) return err;
    project<true><<<dim3(Ep2FF/128,Ep2Routes),512,0,stream>>>(r,table,tmp);
    if (auto err=hipGetLastError()) return err;
    project<false><<<dim3(Ep2L/128,Ep2Routes),512,0,stream>>>(r,table,tmp);
    if (auto err=hipGetLastError()) return err;
    collect<<<dim3(Ep2L/128,4),128,0,stream>>>(r,tmp,out);
    return hipGetLastError();
}

hipError_t enqueue_ep2_exchange(Ep2Mailbox* box, Ep2Worker* w,
                                const Ep2Expert* table, int hot, unsigned polls, hipStream_t stream) {
    if (!box || !w || !table || hot<64 || hot>128 || !polls) return hipErrorInvalidValue;
    receive<<<1,256,0,stream>>>(box,w,hot,polls);
    if (auto err=hipGetLastError()) return err;
    if (auto err=launch_ep2(&w->req,table,&w->tmp,&w->rsp,stream)) return err;
    reply<<<1,256,0,stream>>>(box,w);
    return hipGetLastError();
}
} // namespace hf::pro7_sidecar
