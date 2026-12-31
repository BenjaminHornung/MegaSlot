#pragma once
// Native-Linux pack / L: device code of the runtime LoRA as the tail of a projection. What a tail is: include/lora_tail.hpp.
//
// Same arithmetic in the same order as the kernels in nemochonk_runtime_lora.cu, so the bits are the same
// (tests/test_lora_rows_cpu.cpp runs both). Only the memory accesses differ:
//   - The old kernels load a few values, wait, compute and load the next ones: 30 to 60 round trips to memory per target, one after
//     the other. Here a wave asks for a whole chunk and waits once.
//   - The weight addresses come out of a table in memory. The compiler cannot know that they are global addresses and uses flat_load,
//     which also blocks the queue of the workgroup memory. The casts below say it.
#include <cstring>
#include "lora_tail.hpp"
#include "wide_res_rows.cuh"

namespace hf::lora_rows {

#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
#define HF_LORA_AMD 1
#define HF_LORA_GLOBAL __attribute__((address_space(1)))
typedef uint32_t lora_u32x2 __attribute__((ext_vector_type(2)));
typedef float lora_f32x4 __attribute__((ext_vector_type(4)));
#else
#define HF_LORA_AMD 0
#endif

// ---------------------------------------------------------------- memory
// Address = base + offset of the lane. The base is the same for the whole wave and lives in scalar registers, so all loads of a
// chunk share one vector register for their address.
__device__ __forceinline__ uint32_t same(uint32_t v) { // equal in all lanes of the wave: move it to a scalar register
#if HF_LORA_AMD
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}
template <typename T>
__device__ __forceinline__ const T* base_of(const T* p) {
#if HF_LORA_AMD
    asm("" : "+s"(p)); // stays scalar, and loop strength reduction cannot turn every address into its own vector register pair
#endif
    return p;
}
template <typename T>
__device__ __forceinline__ T load(const void* base, uint32_t off = 0u) {
#if HF_LORA_AMD
    return *(const HF_LORA_GLOBAL T*)((const HF_LORA_GLOBAL char*)base + off);
#else
    T v{};
    std::memcpy(&v, static_cast<const char*>(base) + off, sizeof(T));
    return v;
#endif
}
__device__ __forceinline__ void load2(const void* base, uint32_t off, uint32_t (&v)[2]) {
#if HF_LORA_AMD
    const lora_u32x2 t = load<lora_u32x2>(base, off);
    v[0] = t.x; v[1] = t.y;
#else
    v[0] = load<uint32_t>(base, off); v[1] = load<uint32_t>(base, off + 4u);
#endif
}
__device__ __forceinline__ void load4(const void* base, uint32_t off, float (&v)[4]) {
#if HF_LORA_AMD
    const lora_f32x4 t = load<lora_f32x4>(base, off);
    v[0] = t.x; v[1] = t.y; v[2] = t.z; v[3] = t.w;
#else
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = load<float>(base, off + 4u * k);
#endif
}
// Reads a by-value kernel argument at the place where it is used. Without this, every field sits in a scalar register from the first
// instruction on, right through the main loop of the projection. `offset` = position in the argument block, which has the layout of
// a C struct of all arguments.
template <typename T>
__device__ __forceinline__ T late_arg(const T& arg, size_t offset) {
#if HF_LORA_AMD
    static_assert(sizeof(T) % 4 == 0);
    typedef const __attribute__((address_space(4))) uint32_t* Words;
    Words p = (Words)__builtin_amdgcn_kernarg_segment_ptr() + offset / 4;
    asm("" : "+s"(p));
    uint32_t w[sizeof(T) / 4];
#pragma unroll
    for (int i = 0; i < int(sizeof(T) / 4); ++i) w[i] = p[i];
    T r;
    __builtin_memcpy(&r, w, sizeof(T));
    return r;
#else
    (void)offset;
    return arg;
#endif
}
// Copies a table row. All lanes read the same address. The host fills the tables between two graphs and no kernel writes them, so
// this may be a scalar load.
template <typename T>
__device__ __forceinline__ T load_row(const T* p) {
    static_assert(sizeof(T) % 4 == 0);
    uint32_t w[sizeof(T) / 4];
#if HF_LORA_AMD
    typedef const __attribute__((address_space(4))) uint32_t* Words;
    const Words q = (Words)reinterpret_cast<const uint32_t*>(base_of(p));
#pragma unroll
    for (int i = 0; i < int(sizeof(T) / 4); ++i) w[i] = q[i];
#else
#pragma unroll
    for (int i = 0; i < int(sizeof(T) / 4); ++i) w[i] = reinterpret_cast<const uint32_t*>(p)[i];
#endif
    T r;
    __builtin_memcpy(&r, w, sizeof(T));
    return r;
}
// The value of one lane of the wave, for all lanes.
__device__ __forceinline__ float from_lane(float v, int lane) {
#if HF_LORA_AMD
    return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(v), static_cast<uint32_t>(lane)));
#else
    return __shfl_sync(0xFFFFFFFFu, v, lane);
#endif
}
__device__ __forceinline__ float bf16_lo(uint32_t u) { return __uint_as_float((u & 0xFFFFu) << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }
__device__ __forceinline__ float i8_at(uint32_t u, int k) { return static_cast<float>(static_cast<int8_t>((u >> (8 * k)) & 0xFFu)); }

__device__ __forceinline__ bool phase_on(uint32_t gate, uint32_t phase) { // lora_phase_row_active(). phase: value of the row, 255 = no flags
    return gate == 0u || phase == 255u || phase == (gate == 1u ? 1u : 2u);
}
__device__ __forceinline__ uint32_t phase_of(const LoraTail& t, int m) {
    return t.phase ? same(load<uint8_t>(t.phase + m)) : 255u;
}
__device__ __forceinline__ bool slot_row(const LoraTail& t, int s, LoraSlotBf16& d) {
    // Constant indices: a run-time index would keep the kernel argument in scratch memory.
    const LoraSlotBf16* tb = static_cast<const LoraSlotBf16*>(s == 0 ? t.table[0] : s == 1 ? t.table[1] : t.table[2]);
    if (tb == nullptr) return false;
    if (s == 2) tb = load_row(reinterpret_cast<const LoraSlotBf16* const*>(tb));
    if (tb == nullptr) return false;
    d = load_row(tb + t.slot);
    return d.rank > 0 && d.scale != 0.0f && d.a != nullptr && d.b != nullptr;
}
// Which lane-0 sums end up in the result: 16 + 8 + 4 + 2 + 1, the tree of both old kernels.
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

// ---------------------------------------------------------------- stage 1: h = A x
// The loops have no branches around loads: the compiler would move the loads behind them and wait for each one alone. Lanes, ranks
// and slots without work read something harmless, and their result is dropped or multiplied by zero.
//
// Sums of one rank for SLOTS slots. Lane l of T adds the inputs 4l .. 4l + 3, then those T * 4 further on. CH: steps per round trip.
template <int SLOTS, int T, int ROWS, int CH>
__device__ __forceinline__ void sum_bf16(const uint16_t* const (&a)[SLOTS], const float* x, int n, int last_row, int tid, float (&acc)[SLOTS][ROWS]) {
    const int n4 = n >> 2;
    for (int k0 = 0; k0 < n4; k0 += CH * T) {
        uint32_t aw[SLOTS][CH][2];
        float xv[ROWS][CH][4];
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            const int i = k0 + c * T + tid;
            const uint32_t at = i < n4 ? static_cast<uint32_t>(i) : 0u;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) load2(base_of(a[s]), at << 3, aw[s][c]);
#pragma unroll
            for (int m = 0; m < ROWS; ++m) load4(base_of(x + static_cast<size_t>(min(m, last_row)) * n), at << 4, xv[m][c]);
        }
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            const bool on = k0 + c * T + tid < n4;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const uint32_t lo = on ? aw[s][c][0] : 0u, hi = on ? aw[s][c][1] : 0u;
                const float a0 = bf16_lo(lo), a1 = bf16_hi(lo), a2 = bf16_lo(hi), a3 = bf16_hi(hi);
#pragma unroll
                for (int m = 0; m < ROWS; ++m) acc[s][m] += a0 * xv[m][c][0] + a1 * xv[m][c][1] + a2 * xv[m][c][2] + a3 * xv[m][c][3];
            }
        }
    }
}
// BF16. h[s][m][r] = scale * sum_i A[r][i] * x[m][i].
// WIDE: T = 256, one rank per workgroup. Else T = 128, two ranks per workgroup. ROWS >= min(M - m_base, ROWS).
template <bool WIDE, int ROWS, int CH>
__device__ __forceinline__ void stage1_bf16(const LoraTail& t, int group, int m_base = 0) {
    constexpr int T = WIDE ? 256 : 128, WAVES = T >> 5, HALVES = WIDE ? 1 : 2;
    const int wave_id = static_cast<int>(same(static_cast<uint32_t>(threadIdx.x >> 5)));
    const int half_id = WIDE ? 0 : (wave_id >> 2), tid = threadIdx.x & (T - 1), lane = tid & 31, wave = wave_id & (WAVES - 1);
    const int r = WIDE ? group : 2 * group + half_id;
    const int n = t.in_dim;
    const int rem_m = t.M - m_base;
    if (rem_m <= 0) return;
    const int last_row = rem_m - 1;
    const float* const x_base = t.x + static_cast<size_t>(m_base) * static_cast<size_t>(n);
    const uint16_t* a[3] = {nullptr, nullptr, nullptr};
    float scale[3] = {0.0f, 0.0f, 0.0f};
    uint32_t rows[3] = {0u, 0u, 0u}, phase[ROWS];
    bool wide_loads = (n & 3) == 0 && (reinterpret_cast<uintptr_t>(x_base) & 15u) == 0u;
    int only = -1, slots = 0; // slots that have this rank
#pragma unroll
    for (int m = 0; m < ROWS; ++m) phase[m] = (m < rem_m) ? phase_of(t, m_base + m) : 0u;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        LoraSlotBf16 d;
        if (!slot_row(t, s, d) || r >= d.rank || (d.in_dim > 0 && d.in_dim != n)) continue;
#pragma unroll
        for (int m = 0; m < ROWS; ++m)
            if (m < rem_m && phase_on(d.phase_gate, phase[m])) rows[s] |= 1u << m;
        if (rows[s] == 0u) continue;
        a[s] = d.a + static_cast<size_t>(r) * static_cast<size_t>(n);
        scale[s] = d.scale;
        only = s;
        ++slots;
        if ((reinterpret_cast<uintptr_t>(d.a) & 7u) != 0u) wide_loads = false; // lora_vec4_eligible()
    }
    float acc[3][ROWS];
#pragma unroll
    for (int s = 0; s < 3; ++s)
#pragma unroll
        for (int m = 0; m < ROWS; ++m) acc[s][m] = 0.0f;
    if (slots > 0 && wide_loads) {
        if (slots == 1) { // the usual case: only the living core, or only the static adapter
            const uint16_t* const one[1] = {only == 0 ? a[0] : only == 1 ? a[1] : a[2]};
            float sum[1][ROWS];
#pragma unroll
            for (int m = 0; m < ROWS; ++m) sum[0][m] = 0.0f;
            sum_bf16<1, T, ROWS, CH>(one, x_base, n, last_row, tid, sum);
#pragma unroll
            for (int s = 0; s < 3; ++s)
#pragma unroll
                for (int m = 0; m < ROWS; ++m) acc[s][m] = s == only ? sum[0][m] : 0.0f;
        } else {
            const uint16_t* const some = a[0] ? a[0] : a[1]; // two slots at least, so one of them is there
            const uint16_t* const all[3] = {a[0] ? a[0] : some, a[1] ? a[1] : some, a[2] ? a[2] : some};
            sum_bf16<3, T, ROWS, (CH > 1 ? CH / 2 : 1)>(all, x_base, n, last_row, tid, acc);
        }
    } else if (slots > 0) {
        for (int i = tid; i < n; i += T) {
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                const float av = (a[s] != nullptr) ? bf16_lo(load<uint16_t>(a[s] + i)) : 0.0f;
#pragma unroll
                for (int m = 0; m < ROWS; ++m) acc[s][m] += av * load<float>(x_base + static_cast<size_t>(min(m, last_row)) * n + i);
            }
        }
    }
    __shared__ float s_red[HALVES][3][ROWS][WAVES];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        if (a[s] == nullptr) continue;
#pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            const float v = wave_sum(acc[s][m]);
            if (lane == 0) s_red[half_id][s][m][wave] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < 3; ++s)
#pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                if ((rows[s] & (1u << m)) == 0u) continue;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WAVES; ++w) sum += s_red[half_id][s][m][w];
                t.h[(static_cast<size_t>(s) * t.M + static_cast<size_t>(m_base + m)) * t.stride + r] = scale[s] * sum;
            }
    }
}

// INT8, one slot. h[m][r] = a_scale[r] * sum_i A[r][i] * x[m][i], or with the scales of the input groups inside the sum.
// kLoraTailRanksI8 ranks per workgroup, all rows, 256 lanes per sum.
// GROUPS is specialized out of the K-loop so the common ungrouped INT8 path emits zero gs loads, zero integer division,
// zero 1.0f multiplies, and minimal live VGPRs. For any CH, lane `tid` visits `tid, tid + 256, tid + 512, ...` in identical
// order, preserving bit-exact FP32 accumulation.
template <bool GROUPS, int ROWS, int CH>
__device__ __forceinline__ void sum_int8(const LoraSlotInt8& d, const float* x, int n, int last_row, int r0, int tid,
                                         int n_groups, int grp_shift, float (&acc)[kLoraTailRanksI8][ROWS]) {
    constexpr int Q = kLoraTailRanksI8;
    const int n4 = n >> 2;
    for (int k0 = 0; k0 < n4; k0 += CH * 256) {
        uint32_t aw[Q][CH];
        float gs[GROUPS ? Q : 1][GROUPS ? CH : 1];
        float xv[ROWS][CH][4];
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            const int i = k0 + c * 256 + tid;
            const uint32_t at = i < n4 ? static_cast<uint32_t>(i) : 0u;
            const uint32_t g = GROUPS ? ((grp_shift >= 0) ? ((at << 2) >> grp_shift)
                                                          : ((at << 2) / static_cast<uint32_t>(d.a_group)))
                                      : 0u;
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const size_t r = static_cast<size_t>(min(r0 + q, d.rank - 1));
                aw[q][c] = load<uint32_t>(base_of(d.a + r * n), at << 2);
                if constexpr (GROUPS) gs[q][c] = load<float>(base_of(d.a_groups + r * n_groups), g << 2);
            }
#pragma unroll
            for (int m = 0; m < ROWS; ++m) load4(base_of(x + static_cast<size_t>(min(m, last_row)) * n), at << 4, xv[m][c]);
        }
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            const bool on = k0 + c * 256 + tid < n4;
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const uint32_t w = on ? aw[q][c] : 0u;
                if constexpr (GROUPS) {
                    const float g = gs[q][c];
#pragma unroll
                    for (int m = 0; m < ROWS; ++m) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) acc[q][m] = fmaf(i8_at(w, k), xv[m][c][k] * g, acc[q][m]);
#if HF_LORA_AMD
                        // Keep AMDGPU from hoisting all Q*ROWS*4 (x * g) temporaries simultaneously on ROWS >= 8.
                        if constexpr (ROWS >= 8) asm volatile("" : "+v"(acc[q][m]));
#endif
                    }
                } else {
#pragma unroll
                    for (int m = 0; m < ROWS; ++m) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) acc[q][m] = fmaf(i8_at(w, k), xv[m][c][k], acc[q][m]);
                    }
                }
            }
        }
    }
}

template <int ROWS, int CH>
__device__ __forceinline__ void stage1_int8(const LoraTail& t, int group, int m_base = 0) {
    constexpr int Q = kLoraTailRanksI8;
    // Cap chunking on multi-row INT8 (ROWS >= 4) so the grouped branch never bloats VGPRs and ungrouped stays at high occupancy.
    constexpr int kEffChNoGrp = (ROWS >= 4) ? ((CH > 3) ? 3 : CH) : CH;
    constexpr int kEffChGrp   = (ROWS >= 4) ? 1 : CH;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, n = t.in_dim, r0 = group * Q;
    const int rem_m = t.M - m_base;
    if (rem_m <= 0 || t.table[0] == nullptr) return;
    const int last_row = rem_m - 1;
    const float* const x_base = t.x + static_cast<size_t>(m_base) * static_cast<size_t>(n);
    const LoraSlotInt8 d = load_row(static_cast<const LoraSlotInt8*>(t.table[0]) + t.slot);
    if (r0 >= d.rank || d.a == nullptr || d.a_scale == nullptr || (d.in_dim > 0 && d.in_dim != n)) return;
    const bool wide_loads = (n & 3) == 0 && (reinterpret_cast<uintptr_t>(x_base) & 15u) == 0u && (reinterpret_cast<uintptr_t>(d.a) & 3u) == 0u;
    const bool groups = d.a_groups != nullptr && d.a_group > 0;
    const int n_groups = groups ? (n + d.a_group - 1) / d.a_group : 0;
    const int grp_shift = (groups && (d.a_group & (d.a_group - 1)) == 0) ? __builtin_ctz(static_cast<unsigned>(d.a_group)) : -1;
    float acc[Q][ROWS];
#pragma unroll
    for (int q = 0; q < Q; ++q)
#pragma unroll
        for (int m = 0; m < ROWS; ++m) acc[q][m] = 0.0f;
    if (wide_loads) {
        if (groups) sum_int8<true, ROWS, kEffChGrp>(d, x_base, n, last_row, r0, tid, n_groups, grp_shift, acc);
        else sum_int8<false, ROWS, kEffChNoGrp>(d, x_base, n, last_row, r0, tid, 0, -1, acc);
    } else if (groups) {
        for (int i = tid; i < n; i += 256)
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const size_t r = static_cast<size_t>(min(r0 + q, d.rank - 1));
                const float av = static_cast<float>(load<int8_t>(d.a + r * n + i));
                const int gi = (grp_shift >= 0) ? (i >> grp_shift) : (i / d.a_group);
                const float g = load<float>(d.a_groups + r * n_groups + gi);
#pragma unroll
                for (int m = 0; m < ROWS; ++m) acc[q][m] = fmaf(av, load<float>(x_base + static_cast<size_t>(min(m, last_row)) * n + i) * g, acc[q][m]);
            }
    } else {
        for (int i = tid; i < n; i += 256)
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const size_t r = static_cast<size_t>(min(r0 + q, d.rank - 1));
                const float av = static_cast<float>(load<int8_t>(d.a + r * n + i));
#pragma unroll
                for (int m = 0; m < ROWS; ++m) acc[q][m] = fmaf(av, load<float>(x_base + static_cast<size_t>(min(m, last_row)) * n + i), acc[q][m]);
            }
    }
    __shared__ float s_red[Q][ROWS][8];
    if constexpr (ROWS <= 4) {
        // Interleave wave32 butterfly steps across all Q*ROWS accumulators: identical 16+8+4+2+1 FP32 tree per sum,
        // collapsing Q*ROWS*5 serialized lgkmcnt(0) stalls into 1 full wait + overlapped partial waits.
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int q = 0; q < Q; ++q)
#pragma unroll
                for (int m = 0; m < ROWS; ++m) acc[q][m] += __shfl_down_sync(0xFFFFFFFFu, acc[q][m], off);
        }
        if (lane == 0) {
#pragma unroll
            for (int q = 0; q < Q; ++q)
#pragma unroll
                for (int m = 0; m < ROWS; ++m) s_red[q][m][wave] = acc[q][m];
        }
    } else {
#pragma unroll
        for (int q = 0; q < Q; ++q)
#pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const float v = wave_sum(acc[q][m]);
                if (lane == 0) s_red[q][m][wave] = v;
            }
    }
    __syncthreads();
    const int q = tid >> 4, m = tid & 15; // one lane per result
    if (q < Q && m < ROWS && m < rem_m && r0 + q < d.rank &&
        phase_on(d.phase_gate, t.phase ? load<uint8_t>(t.phase + m_base + m) : 255u)) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_red[q][m][w];
        t.h[static_cast<size_t>(m_base + m) * t.stride + r0 + q] = groups ? sum : sum * load<float>(d.a_scale + r0 + q);
    }
}

// ---------------------------------------------------------------- stage 2: one 128-column block, one row per wave
inline constexpr int kLoraChunk = 4; // software-pipelined 4-rank steps (8 loads in flight, compact L0-I$ body)
// acc += sum_r B[r][o + k] * h[r] for the four columns o + k of a lane. `b` = row 0 of B at the first column of the block.
// in_order: one fused add per rank (relu2 + WHT kernel), else the four-rank groups of runtime_lora_3slot_stage2_mtiled_bt_kernel.
// Single unified wave-uniform body eliminates 2x IN_ORDER template duplication and shrinks kLoraChunk=16 -> double-buffered 4,
// keeping 8 global_load_b64 in flight while cutting stage-2 L0-I$ footprint ~8x with 0-ULP bit-exact FP32 order.
__device__ __forceinline__ void add_ranks_bf16(const uint16_t* b, const float* h, int rank, int out_dim, bool in_order, float (&acc)[4]) {
    constexpr int C = kLoraChunk;
    const int lane = threadIdx.x & 31;
    const bool u_in_order = same(in_order ? 1u : 0u) != 0u;
    const int full = u_in_order ? rank : (rank & ~3);
    const uint32_t off = static_cast<uint32_t>(lane) << 3;
    float h_lane = 0.0f; // lane l holds h[l], then h[32 + l]
    bool on = false;
    if (full > 0) {
        const uint16_t* row = b;
        uint32_t w[C][2];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            row = base_of(row);
            load2(row, off, w[c]);
            if (c + 1 < rank) row += out_dim;
        }
        for (int r0 = 0; r0 < full; r0 += C) {
            if ((r0 & 31) == 0) {
                on = (r0 & ~31) + lane < full;
                h_lane = load<float>(base_of(h + r0), on ? static_cast<uint32_t>(lane) << 2 : 0u);
            }
            const bool has_next = (r0 + C < full);
            uint32_t wn[C][2];
            if (has_next) {
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    row = base_of(row);
                    load2(row, off, wn[c]);
                    if (r0 + C + c + 1 < rank) row += out_dim;
                }
            }
            const float hv = on ? h_lane : 0.0f;
            float hr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) hr[j] = from_lane(hv, (r0 & 31) + j);
            if (u_in_order) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[0] = fmaf(bf16_lo(w[j][0]), hr[j], acc[0]);
                    acc[1] = fmaf(bf16_hi(w[j][0]), hr[j], acc[1]);
                    acc[2] = fmaf(bf16_lo(w[j][1]), hr[j], acc[2]);
                    acc[3] = fmaf(bf16_hi(w[j][1]), hr[j], acc[3]);
                }
            } else {
                acc[0] += bf16_lo(w[0][0]) * hr[0] + bf16_lo(w[1][0]) * hr[1] + bf16_lo(w[2][0]) * hr[2] + bf16_lo(w[3][0]) * hr[3];
                acc[1] += bf16_hi(w[0][0]) * hr[0] + bf16_hi(w[1][0]) * hr[1] + bf16_hi(w[2][0]) * hr[2] + bf16_hi(w[3][0]) * hr[3];
                acc[2] += bf16_lo(w[0][1]) * hr[0] + bf16_lo(w[1][1]) * hr[1] + bf16_lo(w[2][1]) * hr[2] + bf16_lo(w[3][1]) * hr[3];
                acc[3] += bf16_hi(w[0][1]) * hr[0] + bf16_hi(w[1][1]) * hr[1] + bf16_hi(w[2][1]) * hr[2] + bf16_hi(w[3][1]) * hr[3];
            }
            if (has_next) {
#pragma unroll
                for (int c = 0; c < C; ++c) { w[c][0] = wn[c][0]; w[c][1] = wn[c][1]; }
            }
        }
    }
    if (!u_in_order) {
#pragma unroll 1
        for (int r = full; r < rank; ++r) { // rank not divisible by four
            const float hr = load<float>(base_of(h + r));
            uint32_t w[2];
            load2(base_of(b + static_cast<size_t>(r) * out_dim), off, w);
            acc[0] += bf16_lo(w[0]) * hr;
            acc[1] += bf16_hi(w[0]) * hr;
            acc[2] += bf16_lo(w[1]) * hr;
            acc[3] += bf16_hi(w[1]) * hr;
        }
    }
}
// Unified grouped/ungrouped INT8 stage-2 loop: double-buffered C=4 software pipeline (8 global_load_b32 in flight)
// eliminates 80x unrolled i8_at conversions across C=32 + kLoraChunk=16 x <false,true> (cut ~20x, 0-ULP bit-exact).
__device__ __forceinline__ void add_ranks_int8_loop(const LoraSlotInt8& d, const float* h, int out_dim, int first_col,
                                                    bool groups, int n_groups, uint32_t g_off, float (&acc)[4]) {
    constexpr int C = kLoraChunk;
    const int lane = threadIdx.x & 31;
    const bool u_groups = same(groups ? 1u : 0u) != 0u;
    const uint32_t off = static_cast<uint32_t>(lane) << 2;
    const int8_t* row = d.b + first_col;
    const float* scale = u_groups ? d.b_groups : nullptr;
    float h_lane = 0.0f, e_lane = 0.0f;
    bool on = false;
    if (d.rank <= 0) return;
    uint32_t w[C];
    float g[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        row = base_of(row);
        w[c] = load<uint32_t>(row, off);
        if (c + 1 < d.rank) row += out_dim;
        if (u_groups) {
            scale = base_of(scale);
            g[c] = load<float>(scale, g_off);
            if (c + 1 < d.rank) scale += n_groups;
        } else {
            g[c] = 1.0f;
        }
    }
    for (int r0 = 0; r0 < d.rank; r0 += C) {
        if ((r0 & 31) == 0) {
            on = r0 + lane < d.rank;
            h_lane = load<float>(base_of(h + r0), on ? off : 0u);
            e_lane = load<float>(base_of(d.b_scale + r0), on ? off : 0u);
        }
        const bool has_next = (r0 + C < d.rank);
        uint32_t wn[C];
        float gn[C];
        if (has_next) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
                row = base_of(row);
                wn[c] = load<uint32_t>(row, off);
                if (r0 + C + c + 1 < d.rank) row += out_dim;
                if (u_groups) {
                    scale = base_of(scale);
                    gn[c] = load<float>(scale, g_off);
                    if (r0 + C + c + 1 < d.rank) scale += n_groups;
                } else {
                    gn[c] = 1.0f;
                }
            }
        }
        const float hv = on ? h_lane * e_lane : 0.0f;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float hr = from_lane(hv, (r0 & 31) + c);
            // Finite int8 * 1.0f is bit-identical to int8 in IEEE-754 (0-ULP for both grouped and ungrouped).
            const float gc = g[c];
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[k] = fmaf(i8_at(w[c], k) * gc, hr, acc[k]);
        }
        if (has_next) {
#pragma unroll
            for (int c = 0; c < C; ++c) { w[c] = wn[c]; g[c] = gn[c]; }
        }
    }
}
__device__ __forceinline__ void add_ranks_int8(const LoraSlotInt8& d, const float* h, int out_dim, int first_col, float (&acc)[4]) {
    const int lane = threadIdx.x & 31;
    const bool groups = d.b_groups != nullptr && d.b_group > 0;
    if (!groups) {
        add_ranks_int8_loop(d, h, out_dim, first_col, false, 0, 0u, acc);
        return;
    }
    const int n_groups = (out_dim + d.b_group - 1) / d.b_group;
    const uint32_t off = static_cast<uint32_t>(lane) << 2;
    const int8_t* row = d.b + first_col;
    if ((d.b_group & 3) != 0) { // every column with its own scale: nobody quantises like this, slow but right
#pragma unroll 1
        for (int r = 0; r < d.rank; ++r) {
            const float hr = load<float>(base_of(h + r)) * load<float>(base_of(d.b_scale + r));
            const uint32_t w = load<uint32_t>(base_of(row + static_cast<size_t>(r) * out_dim), off);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t g = (static_cast<uint32_t>(first_col + 4 * lane + k)) / static_cast<uint32_t>(d.b_group);
                acc[k] = fmaf(i8_at(w, k) * load<float>(base_of(d.b_groups + static_cast<size_t>(r) * n_groups), g << 2), hr, acc[k]);
            }
        }
        return;
    }
    const uint32_t col = static_cast<uint32_t>(first_col + 4 * lane);
    const uint32_t g_idx = ((d.b_group & (d.b_group - 1)) == 0)
        ? (col >> __builtin_ctz(static_cast<unsigned>(d.b_group)))
        : (col / static_cast<uint32_t>(d.b_group));
    add_ranks_int8_loop(d, h, out_dim, first_col, true, n_groups, g_idx << 2, acc);
}

// clamped_relu2 as in lora_clamped_relu2_scalar() (BF16) and lora_clamped_relu2_inv() (INT8). The two old kernels differ here.
__device__ __forceinline__ float relu2_bf16(float v, float clamp) {
    if (v <= 0.0f) return 0.0f;
    if (clamp > 0.0f) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
        const float u = v * __builtin_amdgcn_rcpf(clamp);
        const float uc = (u > 40.0f) ? 40.0f : u;
        float th;
        if (uc < 0.0625f) {
            const float z = uc * uc;
            th = uc * (1.0f + z * (-0.333333333f + z * 0.133333333f));
        } else {
            th = 1.0f - 2.0f * __builtin_amdgcn_rcpf(__builtin_amdgcn_exp2f(uc * 2.8853900818f) + 1.0f);
        }
        const float t = clamp * th;
#else
        const float t = clamp * tanhf(v / clamp);
#endif
        return t * t;
    }
    return v * v;
}
__device__ __forceinline__ float relu2_int8(float v, float clamp, float inv) {
    if (v <= 0.0f) return 0.0f;
    if (clamp > 0.0f) {
        const float t = clamp * tanhf(v * inv);
        return t * t;
    }
    return v * v;
}
// lora_wht128_warp_f32_unscaled()
__device__ __forceinline__ void wht128(float (&v)[4]) {
    const int lane = threadIdx.x & 31;
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = s0 + s1; v[1] = d0 + d1; v[2] = s0 - s1; v[3] = d0 - d1;
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const uint32_t sm = (lane & stride) ? 0x80000000u : 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t i = __float_as_uint(v[k]), q = __shfl_xor(i, stride, 32);
            v[k] = __uint_as_float(i ^ sm) + __uint_as_float(q);
        }
    }
}
__device__ __forceinline__ uint32_t fp16x2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return __builtin_bit_cast(uint32_t, h);
}

// Row m of block blk. One wave, no barrier inside.
template <int ForceInt8 = -1>
__device__ __forceinline__ void run_row(const LoraTail& t, int blk, int m) {
    const uint32_t lane = threadIdx.x & 31;
    const bool int8 = (ForceInt8 >= 0) ? (ForceInt8 != 0) : ((t.kind & LoraTail::Int8) != 0), relu2 = (t.kind & LoraTail::Relu2Wht) != 0;
    const int col = blk << 7;
    const size_t at = static_cast<size_t>(m) * t.out_dim + col; // first column of the block in this row
    float* const y_row = t.y + at;
    const uint32_t phase = phase_of(t, m);
    float y[4], acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool any = false;
    load4(base_of(y_row), lane << 4, y);
    if (int8) {
        const LoraSlotInt8 d = load_row(static_cast<const LoraSlotInt8*>(t.table[0]) + t.slot);
        any = d.rank > 0 && d.b != nullptr && d.b_scale != nullptr && (d.out_dim <= 0 || d.out_dim == t.out_dim) && phase_on(d.phase_gate, phase);
        if (any) add_ranks_int8(d, t.h + static_cast<size_t>(m) * t.stride, t.out_dim, col, acc);
    } else {
        for (int s = 0; s < 3; ++s) {
            LoraSlotBf16 d;
            if (!slot_row(t, s, d) || (d.out_dim > 0 && d.out_dim != t.out_dim) || !phase_on(d.phase_gate, phase)) continue;
            any = true;
            const float* const h = t.h + (static_cast<size_t>(s) * t.M + m) * t.stride;
            add_ranks_bf16(d.b + col, h, d.rank, t.out_dim, relu2, acc);
        }
    }
    if (!relu2) {
        if (any) wide_res_rows::store<float4>(y_row, lane << 4, 0, make_float4(y[0] + acc[0], y[1] + acc[1], y[2] + acc[2], y[3] + acc[3]));
        return;
    }
    uint32_t signs[2];
    load2(base_of(static_cast<const uint16_t*>(t.w2_suh) + col), lane << 3, signs);
    const float inv = (t.clamp > 0.0f) ? 1.0f / t.clamp : 0.0f;
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = int8 ? relu2_int8(y[k] + acc[k], t.clamp, inv) : relu2_bf16(y[k] + acc[k], t.clamp);
    if (t.kind & LoraTail::KeepAct) wide_res_rows::store<float4>(y_row, lane << 4, 0, make_float4(v[0], v[1], v[2], v[3]));
    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)
    const float2 u01 = __half22float2(__builtin_bit_cast(__half2, signs[0])), u23 = __half22float2(__builtin_bit_cast(__half2, signs[1]));
    v[0] = v[0] * (u01.x * kScale);
    v[1] = v[1] * (u01.y * kScale);
    v[2] = v[2] * (u23.x * kScale);
    v[3] = v[3] * (u23.y * kScale);
    wht128(v);
    wide_res_rows::store<uint2>(static_cast<uint16_t*>(t.rotated) + at, lane << 3, 0, make_uint2(fp16x2(v[0], v[1]), fp16x2(v[2], v[3])));
}

// ---------------------------------------------------------------- who runs what
__device__ __forceinline__ bool last_of(uint32_t* counter, uint32_t total) { // one lane. Sets the counter back for the next use
#if HF_LORA_AMD
    HF_LORA_GLOBAL uint32_t* const gc = (HF_LORA_GLOBAL uint32_t*)(counter);
    const bool last = __scoped_atomic_fetch_add(gc, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1u == total;
    if (last) __scoped_atomic_store_n(gc, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#elif defined(__HIP_PLATFORM_AMD__)
    const bool last = __scoped_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1u == total;
    if (last) __scoped_atomic_store_n(counter, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
    const bool last = atomicAdd(counter, 1u) + 1u == total;
    if (last) *counter = 0u;
#endif
    return last;
}
__device__ __forceinline__ void acquire() { // every wave drops its stale cache lines
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
#endif
}
// The epilogue of the projection has stored block `blk`. True in all lanes: this group came second and has run stage 2, the block is
// final. False: stage 1 is still running and will do it.
__device__ __forceinline__ bool arrive_and_run(const LoraTail& t, int blk) {
    __syncthreads(); // all waves have stored their rows
    __shared__ int s_mine;
    if (threadIdx.x == 0) s_mine = last_of(t.arrivals + blk, 2u);
    __syncthreads();
    if (!s_mine) return false;
    acquire();
    const int m0 = static_cast<int>(same(static_cast<uint32_t>(threadIdx.x >> 5)));
    for (int m = m0; m < t.M; m += 8) run_row(t, blk, m);
    return true;
}
// End of the stage-1 kernel. The last workgroup reports to all blocks at once. Blocks whose projection was faster are left to it,
// its waves share them row by row.
template <int ForceInt8 = -1>
__device__ __forceinline__ void finish_stage1(const LoraTail& early, size_t lora_offset, const WideResTail& next, size_t next_offset) {
    __syncthreads(); // all waves have stored their part of h
    LoraTail lora = late_arg(early, lora_offset);
    if (lora.groups < 1) return;
    __shared__ int s_last;
    if (threadIdx.x == 0) s_last = last_of(lora.groups_done, static_cast<uint32_t>(lora.groups));
    __syncthreads();
    if (!s_last) return;
    __shared__ int s_mine[kLoraTailMaxBlocks];
    __shared__ float s_count[8];
    const int tid = threadIdx.x, blocks = lora.out_dim >> 7;
    int mine = 0;
    if (tid < blocks && tid < kLoraTailMaxBlocks) {
        mine = last_of(lora.arrivals + tid, 2u);
        s_mine[tid] = mine;
    }
    const float in_wave = wave_sum(static_cast<float>(mine));
    if ((tid & 31) == 0) s_count[tid >> 5] = in_wave;
    __syncthreads();
    acquire();
    const int done = static_cast<int>(wide_res_rows::uniform(s_count[0] + s_count[1] + s_count[2])); // 96 blocks = 3 waves
    if (done == 0) return;
    if (lora.M >= 1) {
        int b = 0, m = static_cast<int>(same(static_cast<uint32_t>(tid >> 5)));
        while (true) {
            lora = late_arg(early, lora_offset); // again: 30 scalar registers less to keep across the loop
            if (lora.M < 1) break;
            while (m >= lora.M) { m -= lora.M; ++b; }
            if (b >= (lora.out_dim >> 7) || b >= kLoraTailMaxBlocks) break;
            if (same(static_cast<uint32_t>(s_mine[b])) != 0u) run_row<ForceInt8>(lora, b, m);
            m += 8;
        }
    }
    const WideResTail residual = late_arg(next, next_offset);
    if (residual.arrivals) wide_res_rows::arrive_and_run(residual, static_cast<unsigned int>(done));
}

} // namespace hf::lora_rows
