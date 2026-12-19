// EXL3 multi-BPW GPU dequant + linear parity: K = 1, 2, 3, 4, 5, 6, 8.
//
// For every supported bit width the kernel:
//   1. decodes one 16x16 mul1 trellis tile with dq8_mul1_bits_mma_a<K> and compares
//      it bit-exactly against an independent in-kernel reference that walks the
//      ExLlamaV3 bit stream (MSB-first, tail-biting) without any lane shuffles;
//   2. checks the smem/direct overloads against the unified decoder where one exists;
//   3. scatters both results into the m16n8k16 Operand-A fragment layout and compares
//      a 16-wide linear projection (fragment mapping parity).
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"
#include "kernel_contract.cuh"
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("  [ok]   %s\n", msg);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", msg);
    }
}

// Independent reference: element t owns the 16-bit window ending at bit (t + 257) * BITS
// of the MSB-first tail-biting bit stream.
template <int BITS>
__device__ __forceinline__ uint16_t naive_state(const uint32_t* __restrict__ tile, int t) {
    constexpr int total_bits = 256 * BITS;
    const int b_start = (t + 257) * BITS - 16;
    uint32_t val = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int p = (b_start + i) % total_bits;
        const int w = p >> 5;
        const int bit_pos = 31 - (p & 31);
        val = (val << 1) | ((tile[w] >> bit_pos) & 1u);
    }
    return static_cast<uint16_t>(val);
}

template <int BITS>
__global__ void exl3_multi_bpw_kernel(
    const uint32_t* __restrict__ tiles,
    int* __restrict__ mismatch_dequant,
    int* __restrict__ mismatch_linear
) {
    __shared__ float wt[16][16];
    __shared__ float wr[16][16];
    __shared__ float xv[16];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint32_t* tp = tiles + static_cast<size_t>(blockIdx.x) * (8 * BITS);
    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);

    uint32_t a0, a1, a2, a3;
    hf::dq8_mul1_bits_mma_a<BITS>(tp, lane, m5, m6, a0, a1, a2, a3);

    uint16_t st[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = naive_state<BITS>(tp, lane * 8 + i);
    const half2 r00 = hf::decode_mul1_2(st[0], st[1]);
    const half2 r01 = hf::decode_mul1_2(st[2], st[3]);
    const half2 r10 = hf::decode_mul1_2(st[4], st[5]);
    const half2 r11 = hf::decode_mul1_2(st[6], st[7]);
    const uint32_t ref0 = *reinterpret_cast<const uint32_t*>(&r00);
    const uint32_t ref1 = *reinterpret_cast<const uint32_t*>(&r10);
    const uint32_t ref2 = *reinterpret_cast<const uint32_t*>(&r01);
    const uint32_t ref3 = *reinterpret_cast<const uint32_t*>(&r11);
    if (a0 != ref0 || a1 != ref1 || a2 != ref2 || a3 != ref3) atomicAdd(mismatch_dequant, 1);

    // Direct / smem-compatible overloads (where provided) must agree with the unified decoder.
    if constexpr (BITS == 1 || BITS == 2 || BITS == 3 || BITS == 4 || BITS == 6) {
        uint32_t b0, b1, b2, b3;
        if constexpr (BITS == 1)      hf::dq8_mul1_1bit_mma_a(tp, lane, b0, b1, b2, b3);
        else if constexpr (BITS == 2) hf::dq8_mul1_2bit_mma_a(tp, lane, b0, b1, b2, b3);
        else if constexpr (BITS == 3) hf::dq8_mul1_3bit_mma_a(tp, lane, b0, b1, b2, b3);
        else if constexpr (BITS == 4) hf::dq8_mul1_4bit_reg_mma_a(tp[lane], lane, b0, b1, b2, b3);
        else                          hf::dq8_mul1_6bit_vara_mma_a(tp, m6, b0, b1, b2, b3);
        if (b0 != a0 || b1 != a1 || b2 != a2 || b3 != a3) atomicAdd(mismatch_dequant, 1);
    }

    // Scatter into the m16n8k16 Operand-A layout:
    //   a0 -> (n, k), a1 -> (n+8, k), a2 -> (n, k+8), a3 -> (n+8, k+8)
    const int n0 = lane >> 2;
    const int k0 = (lane & 3) << 1;
    auto put = [&](float (*w)[16], uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
        const half2 p0 = *reinterpret_cast<const half2*>(&u0);
        const half2 p1 = *reinterpret_cast<const half2*>(&u1);
        const half2 p2 = *reinterpret_cast<const half2*>(&u2);
        const half2 p3 = *reinterpret_cast<const half2*>(&u3);
        w[n0][k0]         = __low2float(p0);  w[n0][k0 + 1]         = __high2float(p0);
        w[n0 + 8][k0]     = __low2float(p1);  w[n0 + 8][k0 + 1]     = __high2float(p1);
        w[n0][k0 + 8]     = __low2float(p2);  w[n0][k0 + 9]         = __high2float(p2);
        w[n0 + 8][k0 + 8] = __low2float(p3);  w[n0 + 8][k0 + 9]     = __high2float(p3);
    };
    put(wt, a0, a1, a2, a3);
    put(wr, ref0, ref1, ref2, ref3);
    if (lane < 16) xv[lane] = static_cast<float>(static_cast<int>(lane % 7) - 3);
    __syncthreads();

    if (lane < 16) {
        float yt = 0.0f, yr = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            yt += xv[k] * wt[lane][k];
            yr += xv[k] * wr[lane][k];
        }
        if (fabsf(yt - yr) > 1e-4f * (1.0f + fabsf(yr))) atomicAdd(mismatch_linear, 1);
    }
}

struct TestBuffers {
    uint32_t* tiles = nullptr;
    int* mismatch_dequant = nullptr;
    int* mismatch_linear = nullptr;
};

TestBuffers alloc_buffers(size_t n_words) {
    TestBuffers b;
    if (cudaMalloc(&b.tiles, n_words * sizeof(uint32_t)) != cudaSuccess) std::abort();
    if (cudaMalloc(&b.mismatch_dequant, sizeof(int)) != cudaSuccess) std::abort();
    if (cudaMalloc(&b.mismatch_linear, sizeof(int)) != cudaSuccess) std::abort();
    if (cudaMemset(b.mismatch_dequant, 0, sizeof(int)) != cudaSuccess) std::abort();
    if (cudaMemset(b.mismatch_linear, 0, sizeof(int)) != cudaSuccess) std::abort();
    return b;
}

void free_buffers(TestBuffers& b) {
    cudaFree(b.tiles);
    cudaFree(b.mismatch_dequant);
    cudaFree(b.mismatch_linear);
}

// Run one bit width; returns true when every check passed.
bool run_bits(int bits, const std::vector<uint32_t>& host_tiles, int n_tiles) {
    TestBuffers buf = alloc_buffers(host_tiles.size());
    if (cudaMemcpy(buf.tiles, host_tiles.data(), host_tiles.size() * sizeof(uint32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        std::abort();
    }
    switch (bits) {
        case 1: exl3_multi_bpw_kernel<1><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        case 2: exl3_multi_bpw_kernel<2><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        case 3: exl3_multi_bpw_kernel<3><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        case 4: exl3_multi_bpw_kernel<4><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        case 5: exl3_multi_bpw_kernel<5><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        case 6: exl3_multi_bpw_kernel<6><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        default: exl3_multi_bpw_kernel<8><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
    }
    int h_dequant = -1, h_linear = -1;
    const bool ok =
        cudaDeviceSynchronize() == cudaSuccess &&
        cudaMemcpy(&h_dequant, buf.mismatch_dequant, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(&h_linear, buf.mismatch_linear, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
        h_dequant == 0 && h_linear == 0;
    if (!ok) {
        std::printf("  K=%d: dequant mismatches=%d linear mismatches=%d\n", bits, h_dequant, h_linear);
    }
    free_buffers(buf);
    return ok;
}

uint32_t mix_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float pattern_f(size_t i, uint32_t salt, float scale) {
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    x = mix_u32(x);
    return (static_cast<float>(x & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f) * scale;
}

std::vector<half> make_f16(size_t n, uint32_t salt, float scale) {
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2half_rn(pattern_f(i, salt, scale));
    return v;
}

std::vector<uint16_t> make_trellis(size_t words, uint32_t salt) {
    std::vector<uint16_t> v(words);
    for (size_t i = 0; i < words; ++i) {
        const uint32_t x = mix_u32(static_cast<uint32_t>(i) * 2654435761u + salt * 97u);
        v[i] = static_cast<uint16_t>(x >> 16);
    }
    return v;
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DeviceBuffer(size_t n) : count(n) {
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), (n == 0 ? 1 : n) * sizeof(T)) != cudaSuccess) {
            std::abort();
        }
    }
    ~DeviceBuffer() {
        if (ptr != nullptr) (void)cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const std::vector<T>& src) const {
        if (!src.empty() &&
            cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
            std::abort();
        }
    }
    void download(std::vector<T>& dst) const {
        if (!dst.empty() &&
            cudaMemcpy(dst.data(), ptr, dst.size() * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::abort();
        }
    }
};

struct AuxStreamGuard {
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;

    ~AuxStreamGuard() {
        if (ev_join != nullptr) (void)cudaEventDestroy(ev_join);
        if (ev_fork != nullptr) (void)cudaEventDestroy(ev_fork);
        if (stream != nullptr) (void)cudaStreamDestroy(stream);
    }
};

void check_moe_parity(const char* tag, const float* ref, const float* cand, int n) {
    bool finite = true;
    float max_abs_diff = 0.0f;
    double dot = 0.0, norm_ref = 0.0, norm_cand = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(cand[i])) finite = false;
        const float diff = std::fabs(ref[i] - cand[i]);
        if (diff > max_abs_diff) max_abs_diff = diff;
        dot += static_cast<double>(ref[i]) * static_cast<double>(cand[i]);
        norm_ref += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        norm_cand += static_cast<double>(cand[i]) * static_cast<double>(cand[i]);
    }
    const float cosine = (norm_ref > 0.0 && norm_cand > 0.0)
        ? static_cast<float>(dot / std::sqrt(norm_ref * norm_cand))
        : 0.0f;
    const bool nonzero = (norm_ref > 0.0 && norm_cand > 0.0);
    char msg[256];
    std::snprintf(msg, sizeof(msg), "%s: finite, nonzero, zero NaN/Inf", tag);
    check(finite && nonzero, msg);
    std::snprintf(msg, sizeof(msg), "%s: max_abs_diff < 2e-3 (%.6g)", tag, max_abs_diff);
    check(max_abs_diff < 2e-3f, msg);
    std::snprintf(msg, sizeof(msg), "%s: cosine > 0.99995 (%.8f)", tag, cosine);
    check(cosine > 0.99995f, msg);
}

struct MoEBpwCase {
    const char* name;
    int gate_bits;
    int up_bits;
    int down_bits;
    int shared_gate_bits;
    int shared_up_bits;
    int shared_down_bits;
};

void run_moe_m1_mixed_bpw(const MoEBpwCase& tc, uint32_t salt) {
    constexpr int H = hf::ModelConfig::HIDDEN_SIZE;
    constexpr int EI = hf::ModelConfig::MOE_INTERMEDIATE;
    constexpr int SH = hf::ModelConfig::SHARED_INTERMEDIATE;
    constexpr int NE = hf::ModelConfig::NUM_EXPERTS;
    constexpr int kRouted = 8;
    constexpr size_t kWordsPerBit = 65536ULL;

    std::vector<half> h_x(H);
    for (int i = 0; i < H; ++i) {
        float v = pattern_f(static_cast<size_t>(i), salt, 0.25f);
        if (std::fabs(v) < 0.03f) v = (v >= 0.0f ? 0.05f : -0.05f);
        h_x[i] = __float2half_rn(v);
    }
    std::vector<half> h_x2(static_cast<size_t>(2) * H);
    for (int i = 0; i < H; ++i) {
        h_x2[i] = h_x[i];
        h_x2[H + i] = h_x[i];
    }
    std::vector<half> h_router(static_cast<size_t>(NE) * H, __float2half_rn(0.0f));
    for (int e = 0; e < kRouted; ++e) {
        const float scale = 0.001f * static_cast<float>(kRouted - e);
        half* row = &h_router[static_cast<size_t>(e) * H];
        for (int j = 0; j < H; ++j) {
            const float xv = __half2float(h_x[j]);
            row[j] = __float2half_rn((xv >= 0.0f ? 1.0f : -1.0f) * scale);
        }
    }

    const size_t gate_words = static_cast<size_t>(kRouted) * kWordsPerBit * static_cast<size_t>(tc.gate_bits);
    const size_t up_words = static_cast<size_t>(kRouted) * kWordsPerBit * static_cast<size_t>(tc.up_bits);
    const size_t down_words = static_cast<size_t>(kRouted) * kWordsPerBit * static_cast<size_t>(tc.down_bits);
    const size_t sh_gate_words = kWordsPerBit * static_cast<size_t>(tc.shared_gate_bits);
    const size_t sh_up_words = kWordsPerBit * static_cast<size_t>(tc.shared_up_bits);
    const size_t sh_down_words = kWordsPerBit * static_cast<size_t>(tc.shared_down_bits);

    DeviceBuffer<uint16_t> d_gate_tr(gate_words), d_up_tr(up_words), d_down_tr(down_words);
    DeviceBuffer<uint16_t> d_sh_gate_tr(sh_gate_words), d_sh_up_tr(sh_up_words), d_sh_down_tr(sh_down_words);
    d_gate_tr.upload(make_trellis(gate_words, salt + 11u));
    d_up_tr.upload(make_trellis(up_words, salt + 12u));
    d_down_tr.upload(make_trellis(down_words, salt + 13u));
    d_sh_gate_tr.upload(make_trellis(sh_gate_words, salt + 14u));
    d_sh_up_tr.upload(make_trellis(sh_up_words, salt + 15u));
    d_sh_down_tr.upload(make_trellis(sh_down_words, salt + 16u));

    DeviceBuffer<half> d_router_gate(static_cast<size_t>(NE) * H);
    DeviceBuffer<half> d_shared_gate_row(H);
    DeviceBuffer<half> d_gate_suh(static_cast<size_t>(kRouted) * H);
    DeviceBuffer<half> d_up_suh(static_cast<size_t>(kRouted) * H);
    DeviceBuffer<half> d_gate_svh(static_cast<size_t>(kRouted) * EI);
    DeviceBuffer<half> d_up_svh(static_cast<size_t>(kRouted) * EI);
    DeviceBuffer<half> d_down_suh(static_cast<size_t>(kRouted) * EI);
    DeviceBuffer<half> d_down_svh(static_cast<size_t>(kRouted) * H);
    DeviceBuffer<half> d_sh_gate_suh(H);
    DeviceBuffer<half> d_sh_up_suh(H);
    DeviceBuffer<half> d_sh_gate_svh(SH);
    DeviceBuffer<half> d_sh_up_svh(SH);
    DeviceBuffer<half> d_sh_down_suh(EI);
    DeviceBuffer<half> d_sh_down_svh(H);
    d_router_gate.upload(h_router);
    d_shared_gate_row.upload(make_f16(H, salt + 21u, 0.01f));
    d_gate_suh.upload(make_f16(static_cast<size_t>(kRouted) * H, salt + 22u, 0.25f));
    d_up_suh.upload(make_f16(static_cast<size_t>(kRouted) * H, salt + 23u, 0.25f));
    d_gate_svh.upload(make_f16(static_cast<size_t>(kRouted) * EI, salt + 24u, 0.25f));
    d_up_svh.upload(make_f16(static_cast<size_t>(kRouted) * EI, salt + 25u, 0.25f));
    d_down_suh.upload(make_f16(static_cast<size_t>(kRouted) * EI, salt + 26u, 0.25f));
    d_down_svh.upload(make_f16(static_cast<size_t>(kRouted) * H, salt + 27u, 0.25f));
    d_sh_gate_suh.upload(make_f16(H, salt + 28u, 0.25f));
    d_sh_up_suh.upload(make_f16(H, salt + 29u, 0.25f));
    d_sh_gate_svh.upload(make_f16(SH, salt + 30u, 0.25f));
    d_sh_up_svh.upload(make_f16(SH, salt + 31u, 0.25f));
    d_sh_down_suh.upload(make_f16(EI, salt + 32u, 0.25f));
    d_sh_down_svh.upload(make_f16(H, salt + 33u, 0.25f));

    DeviceBuffer<half> d_x1(H), d_x2(static_cast<size_t>(2) * H);
    d_x1.upload(h_x);
    d_x2.upload(h_x2);
    DeviceBuffer<float> d_out_ref(static_cast<size_t>(2) * H), d_out_fused(H);
    DeviceBuffer<float> d_out_portable(H), d_out_dual(H);
    DeviceBuffer<uint8_t> d_scratch(64ULL << 20);

    hf::MoEWeights moe{};
    moe.router_gate = d_router_gate.ptr;
    moe.shared_expert_gate = d_shared_gate_row.ptr;
    moe.gate_trellis = d_gate_tr.ptr;
    moe.gate_suh = d_gate_suh.ptr;
    moe.gate_svh = d_gate_svh.ptr;
    moe.up_trellis = d_up_tr.ptr;
    moe.up_suh = d_up_suh.ptr;
    moe.up_svh = d_up_svh.ptr;
    moe.down_trellis = d_down_tr.ptr;
    moe.down_suh = d_down_suh.ptr;
    moe.down_svh = d_down_svh.ptr;
    moe.gate_bits = tc.gate_bits;
    moe.up_bits = tc.up_bits;
    moe.down_bits = tc.down_bits;
    moe.gate_trellis_stride = kWordsPerBit * static_cast<size_t>(tc.gate_bits);
    moe.up_trellis_stride = kWordsPerBit * static_cast<size_t>(tc.up_bits);
    moe.down_trellis_stride = kWordsPerBit * static_cast<size_t>(tc.down_bits);
    moe.shared_gate.trellis = d_sh_gate_tr.ptr;
    moe.shared_gate.suh = d_sh_gate_suh.ptr;
    moe.shared_gate.svh = d_sh_gate_svh.ptr;
    moe.shared_gate.in_features = H;
    moe.shared_gate.out_features = SH;
    moe.shared_gate.bits = tc.shared_gate_bits;
    moe.shared_up.trellis = d_sh_up_tr.ptr;
    moe.shared_up.suh = d_sh_up_suh.ptr;
    moe.shared_up.svh = d_sh_up_svh.ptr;
    moe.shared_up.in_features = H;
    moe.shared_up.out_features = SH;
    moe.shared_up.bits = tc.shared_up_bits;
    moe.shared_down.trellis = d_sh_down_tr.ptr;
    moe.shared_down.suh = d_sh_down_suh.ptr;
    moe.shared_down.svh = d_sh_down_svh.ptr;
    moe.shared_down.in_features = EI;
    moe.shared_down.out_features = H;
    moe.shared_down.bits = tc.shared_down_bits;

    cudaStream_t stream = nullptr;
    AuxStreamGuard aux;
    const bool have_aux =
        cudaStreamCreate(&aux.stream) == cudaSuccess &&
        cudaEventCreateWithFlags(&aux.ev_fork, cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&aux.ev_join, cudaEventDisableTiming) == cudaSuccess;
    if (!have_aux) {
        check(false, "aux stream/events created for dual-stream M=1 parity");
        return;
    }

    try {
        hf::launch_moe_forward(d_x2.ptr, moe, d_out_ref.ptr, d_scratch.ptr, 2, stream,
                               nullptr, nullptr, nullptr, -1, 0, 0, 0, nullptr, nullptr);
        hf::launch_moe_forward(d_x1.ptr, moe, d_out_fused.ptr, d_scratch.ptr, 1, stream,
                               nullptr, nullptr, nullptr, -1, 0, 1, 0, nullptr, nullptr);
        hf::launch_moe_forward(d_x1.ptr, moe, d_out_portable.ptr, d_scratch.ptr, 1, stream,
                               nullptr, nullptr, nullptr, -1, 0, 0, 0, nullptr, nullptr);
        hf::launch_moe_forward(d_x1.ptr, moe, d_out_dual.ptr, d_scratch.ptr, 1, stream,
                               aux.stream, aux.ev_fork, aux.ev_join, -1, 0, 1, 0, nullptr, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, "cudaDeviceSynchronize after launch_moe_forward");
            return;
        }
    } catch (const std::exception& e) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s: launch_moe_forward exception: %s", tc.name, e.what());
        check(false, msg);
        return;
    }

    std::vector<float> h_ref(static_cast<size_t>(2) * H), h_fused(H), h_portable(H), h_dual(H);
    d_out_ref.download(h_ref);
    d_out_fused.download(h_fused);
    d_out_portable.download(h_portable);
    d_out_dual.download(h_dual);

    char tag[256];
    std::snprintf(tag, sizeof(tag), "%s M=1 fused", tc.name);
    check_moe_parity(tag, h_ref.data(), h_fused.data(), H);
    std::snprintf(tag, sizeof(tag), "%s M=1 portable", tc.name);
    check_moe_parity(tag, h_ref.data(), h_portable.data(), H);
    std::snprintf(tag, sizeof(tag), "%s M=1 dual-stream", tc.name);
    check_moe_parity(tag, h_ref.data(), h_dual.data(), H);
}

} // namespace

int main() {
    std::printf("== EXL3 multi-BPW (K = 1,2,3,4,5,6,8) ==\n");

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaSetDevice(dev) != cudaSuccess) {
        std::printf("  [skip] no GPU device\n");
        return 0;
    }

    std::mt19937 rng(20261216u);
    const int n_tiles = 8;
    for (int bits : {1, 2, 3, 4, 5, 6, 8}) {
        std::vector<uint32_t> host_tiles(static_cast<size_t>(n_tiles) * 8 * bits);
        for (auto& v : host_tiles) v = rng();
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "K=%d (%d u32 / %d B per tile): GPU dequant bit-exact + fragment linear parity",
                      bits, 8 * bits, 32 * bits);
        check(run_bits(bits, host_tiles, n_tiles), msg);
    }

    std::printf("== EXL3 multi-BPW MoE M=1 fused parity ==\n");
    const MoEBpwCase moe_cases[] = {
        {"Super4 edge gate=4 up=4 down=5 shared=(6,6,6)", 4, 4, 5, 6, 6, 6},
        {"Super4 mid gate=3 up=3 down=4 shared=(6,6,6)", 3, 3, 4, 6, 6, 6},
        {"Mid3 gate=3 up=3 down=3 shared=(5,5,5)", 3, 3, 3, 5, 5, 5},
        {"Low1/2bpw gate=1 up=1 down=2 shared=(4,4,4)", 1, 1, 2, 4, 4, 4},
        {"Low2bpw gate=2 up=2 down=3 shared=(4,4,4)", 2, 2, 3, 4, 4, 4},
        {"High8bpw gate=8 up=8 down=5 shared=(6,6,6)", 8, 8, 5, 6, 6, 6},
    };
    uint32_t moe_salt = 0x2000u;
    for (const auto& tc : moe_cases) {
        std::printf("-- %s --\n", tc.name);
        run_moe_m1_mixed_bpw(tc, moe_salt);
        moe_salt += 37u;
    }

    if (g_fail == 0) std::printf("ALL PASS\n");
    return g_fail ? 1 : 0;
}
