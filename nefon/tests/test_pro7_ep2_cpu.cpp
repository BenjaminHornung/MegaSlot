#include "../pro7_sidecar/pro7_ep2_kernels_gfx906.hpp"
#include "../include/nemochonk_pro7_ep2_bridge.hpp"
// Reuse the repository's bit-at-a-time oracle, including binary16 rounding.
#define main ep2_existing_oracle_main
#include "test_exl3_gfx1100_bitexact_cpu.cpp"
#undef main
#include <bit>
using namespace hf::pro7_sidecar;
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr,"failed %d %s\n",__LINE__,#x); std::exit(1); } } while (0)

static float oracle(uint16_t s) {
    float a=fp16_bits_to_f32(uint16_t(ref_pack_mul1_u16(s,0)));
    return fp16_bits_to_f32(f32_to_fp16_bits_rn(a*EXL3_MUL1_KINV_F32+EXL3_MUL1_KBIAS_F32));
}

static void wht(std::vector<float>& a, bool ref) {
    for (size_t i=0;i<a.size();i+=128) {
        float v[128];
        if (ref) {
            for (unsigned j=0;j<128;++j) {
                double sum=0;
                for (unsigned k=0;k<128;++k)
                    sum+=(std::popcount(j&k)&1) ? -a[i+k] : a[i+k];
                v[j]=float(sum/std::sqrt(128.0));
            }
        } else {
            for (int d=1;d<128;d*=2) {
                for (int j=0;j<128;++j) v[j]=ep2_butterfly(a[i+j],a[i+(j^d)],j,d);
                std::copy_n(v,128,&a[i]);
            }
            for (auto& f:v) f*=Ep2Norm;
        }
        std::copy_n(v,128,&a[i]);
    }
}

static std::vector<float> linear(Ep2Matrix w, std::vector<float> a, int N, bool ref) {
    int K=int(a.size());
    for (int i=0;i<K;++i) a[i]*=float(w.su[i]);
    wht(a,ref);
    std::vector<_Float16> x(K);
    for (int i=0;i<K;++i) x[i]=static_cast<_Float16>(a[i]);
    std::vector<float> y(N);
    if (ref) {
        std::vector<double> sum(N);
        for (int k=0;k<K;k+=16) for (int n=0;n<N;n+=16) {
            auto tile=w.words+(k/16*N/16+n/16)*w.rate2*4;
            for (int t=0;t<256;++t) {
                uint16_t s=w.rate2==3 ? naive_half_state<1>(tile,t) : naive_int_state(tile,w.rate2/2,t);
                REQUIRE(s==ep2_state(tile,w.rate2,t));
                int row=n+t/32+((t&4)?8:0);
                int col=k+2*((t/8)%4)+((t&2)?8:0)+(t&1);
                sum[row]+=double(oracle(s))*float(x[col]);
            }
        }
        std::copy(sum.begin(),sum.end(),y.begin());
    } else {
        for (int n=0;n<N;++n) {
            float p[4];
            for (int j=0;j<4;++j) p[j]=ep2_partial(w,x.data(),K,N,n,j);
            y[n]=(p[0]+p[1])+(p[2]+p[3]);
        }
    }
    wht(y,ref);
    for (int i=0;i<N;++i) y[i]*=float(w.sv[i]);
    return y;
}

static void parity(int bits) {
    Ep2LoadExpert e{Pro7Opcode::Ep2LoadExpert,0,0,2,uint16_t(bits),Ep2FF,0};
    e.bytes=ep2_bytes(e);
    std::vector<uint32_t> blob(e.bytes/4);
    uint64_t seed=1234567;
    for (auto& word:blob) word=uint32_t(xorshift64(seed));
    for (int p=0;p<2;++p) {
        size_t offset=p ? blob.size()-(Ep2L+Ep2FF)/2 : 786432/4;
        auto u=reinterpret_cast<_Float16*>(blob.data()+offset);
        for (int i=0;i<Ep2L+Ep2FF;++i) {
            bool sv=i>=(p ? Ep2FF : Ep2L);
            u[i]=_Float16((xorshift64(seed)&1 ? 1.f : -1.f)*(sv ? 0.02f : 1.f));
        }
    }
    auto ex=ep2_view(blob.data(),e);
    std::vector<float> x(Ep2L);
    for (auto& f:x) f=float(xorshift64(seed)%2048)/1024-1;
    auto run=[&](bool ref) {
        auto z=linear(ex.w1,x,Ep2FF,ref);
        for (float& v:z) {
            double t=0.75*std::tanh(std::max(0.,double(v))/0.75);
            v=ref ? float(t*t) : ep2_relu2(v,0.75f);
        }
        return linear(ex.w2,z,Ep2L,ref);
    };
    auto a=run(false), b=run(true);
    double aa=0,bb=0,ab=0,err=0;
    for (int i=0;i<Ep2L;++i) {
        aa+=double(a[i])*a[i]; bb+=double(b[i])*b[i]; ab+=double(a[i])*b[i];
        err=std::max(err,std::abs(double(a[i])-b[i]));
    }
    double cos=ab/std::sqrt(aa*bb);
    std::printf("W2=%d max_abs=%.9g cos=%.12g\n",bits,err,cos);
    REQUIRE(err<1e-3 && cos>0.9999);
}

int main() {
    for (unsigned s=0;s<65536;++s) REQUIRE(ep2_mul1(s)==oracle(s));
    REQUIRE(ep2_relu2(-3,0)==0 && ep2_relu2(3,0)==9);
    for (int bits:{15,2,3}) parity(bits);
    Pro7ArenaConfig cfg;
    cfg.k_pro=96;
    auto a=Pro7Hbm2ArenaLayout::build_max_fit(cfg);
    REQUIRE(a.ok && a.max_tokens==4723562 && a.bytes_hot_experts==3795677348ull);
    REQUIRE(!Pro7Hbm2ArenaLayout::build(a.max_tokens+1,cfg).ok);
    Ep2Manifest map;
    for (int l=0;l<28;++l) for (int j=0;j<96;++j) {
        Ep2LoadExpert e{Pro7Opcode::Ep2LoadExpert,uint16_t(l),uint16_t(511-j),2,
                        uint16_t(l<2 ? 2 : 15),4096,0};
        e.bytes=ep2_bytes(e);
        REQUIRE(map.append(e,a));
        REQUIRE(!map.append(e,a));
    }
    REQUIRE(map.used==2688ull*1395712+192ull*196608);
    Ep2LayerReq r{};
    r.opcode=Pro7Opcode::Ep2RunLayer;
    r.ticket=1; r.layer=27; r.k=10;
    for (r.m=1;r.m<=4;++r.m) {
        for (int j=0;j<r.k*r.m;++j) {
            float local=0;
            r.weight[j]=0.1f;
            r.slot[j]=ep2_partition(map.expert_slot_map[27],j%2 ? 511 : 1,r.weight[j],local);
            REQUIRE(r.slot[j]==(j%2 ? 27*96 : -1) && local==(j%2 ? 0.f : 0.1f));
        }
        REQUIRE(map.valid(r));
        r.slot[0]=0;
        REQUIRE(!map.valid(r));
    }
    Ep2Manifest spill;
    for (int i=0;i<2688;++i) {
        Ep2LoadExpert e{Pro7Opcode::Ep2LoadExpert,uint16_t(i/96),uint16_t(i%96),
                        2,uint16_t(i<224 ? 2 : 15),4096,0};
        e.bytes=ep2_bytes(e);
        REQUIRE(spill.append(e,a)==(i<2687));
    }
    REQUIRE(spill.expert_slot_map[27][95]==-1);
    cfg.hot_experts_bytes=map.used+156ull*196608;
    std::printf("budget=%llu tokens=%llu minimum=%llu mean_mix_tokens=%llu scratch=%zu req=%zu rsp=%zu\n",
        (unsigned long long)a.bytes_hot_experts,(unsigned long long)a.max_tokens,
        (unsigned long long)map.used,(unsigned long long)Pro7Hbm2ArenaLayout::build_max_fit(cfg).max_tokens,
        sizeof(Ep2Scratch),sizeof(r),sizeof(Ep2LayerRsp));
}
