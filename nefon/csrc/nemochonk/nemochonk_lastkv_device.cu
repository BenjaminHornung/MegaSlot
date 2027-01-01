// ============================================================================
// Wave-120 Track A / Wave-121 Track C: LastKV consumer kernels — sole kernel definition TU
// ============================================================================
// Sole TU that defines and launches the lastkv_* kernels (repo invariant: no raw __global__
// launches across translation units). See nemochonk_lastkv_device.cuh for the contract:
//   Y[rows,256] f32 = X[rows,256] f32 x B[256,256] BF16 ([k][n])
// Unrotated basis in and out; EDEN rotation/unrotation stays inside the K4V2 MQA kernel.
// Graph-safe: stream param, no sync, zero heap. Opt-in via NEFON_LASTKV_DEVICE_ENABLE=1 (default
// off). Eager consumer routing also requires NEFON_LASTKV_ROUTING_ENABLE.
//
// Offline ISA verification (no GPU execution; see scratch/w120_rocket report for the census):
//   compiled with the exact production gfx1100 FLAGS from builds/megaslot-w67/build.ninja
//   (nemochonk_kernels.cu.o block), unbundled with clang-offload-bundler, notes read with
//   llvm-readelf -n: VGPR_SPILL_COUNT = 0 and SGPR_SPILL_COUNT = 0 on every kernel.
// ============================================================================

#include "nemochonk_lastkv_device.cuh"
#include "nemochonk_lastkv_reclaim.hpp"

#if NEFON_LASTKV_DEVICE_HAS_GPU
// Write both row lengths by value so no async copy borrows a host stack address.
namespace hf::nemochonk::lastkv {
__global__ void lastkv_lengths_kernel(int32_t* lengths, int local, int far) {
    lengths[0] = local;
    lengths[1] = far;
}
void launch_lastkv_lengths(int32_t* lengths, int local, int far, LastkvDeviceStream_t stream) {
    lastkv_lengths_kernel<<<1, 1, 0, stream>>>(lengths, local, far);
}

// Wave-123 Track A: compact consumer rings. One thread moves one 8-byte word. Within one launch every
// ring and undo row is touched by exactly one logical row (n <= kRingRows and n <= undo_rows).
__global__ void __launch_bounds__(256)
lastkv_ring_gather_kernel(const uint64_t* __restrict__ ring, const uint64_t* __restrict__ undo,
                          uint64_t* __restrict__ dst, uint32_t first, uint32_t n, uint32_t end,
                          uint32_t undo_rows, uint32_t words) {
    const uint32_t id = blockIdx.x * 256u + threadIdx.x;
    const uint32_t i = id / words, w = id % words;
    if (i >= n) return;
    const uint32_t r = first + i;
    const uint32_t ring_lo = end > kRingRows ? end - kRingRows : 0u;
    const uint64_t v = r >= ring_lo ? ring[size_t(r % kRingRows) * words + w]
                                    : undo[size_t(r % undo_rows) * words + w];
    dst[size_t(i) * words + w] = v;
}

__global__ void __launch_bounds__(256)
lastkv_ring_commit_kernel(uint64_t* __restrict__ ring, uint64_t* __restrict__ undo,
                          const uint64_t* __restrict__ src, uint32_t past, uint32_t n,
                          uint32_t undo_rows, uint32_t words) {
    const uint32_t id = blockIdx.x * 256u + threadIdx.x;
    const uint32_t i = id / words, w = id % words;
    if (i >= n) return;
    const uint32_t r = past + i;
    uint64_t* const slot = ring + size_t(r % kRingRows) * words + w;
    if (r >= kRingRows) undo[size_t((r - kRingRows) % undo_rows) * words + w] = *slot;
    *slot = src[size_t(i) * words + w];
}

__global__ void __launch_bounds__(256)
lastkv_ring_restore_kernel(uint64_t* __restrict__ ring, const uint64_t* __restrict__ undo,
                           uint32_t lo, uint32_t n, uint32_t undo_rows, uint32_t words) {
    const uint32_t id = blockIdx.x * 256u + threadIdx.x;
    const uint32_t i = id / words, w = id % words;
    if (i >= n) return;
    const uint32_t r = lo + i;
    ring[size_t(r % kRingRows) * words + w] = undo[size_t(r % undo_rows) * words + w];
}

__global__ void __launch_bounds__(256)
lastkv_copy_words_kernel(uint64_t* __restrict__ dst, const uint64_t* __restrict__ src, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256u + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void lastkv_group_rows_kernel(int32_t* ctl, int n, int local_len, int local_base0, int far0) {
    const int r = threadIdx.x;
    if (r >= n) return;
    ctl[r] = local_len;
    ctl[kMaxM + r] = 0;
    ctl[2 * kMaxM + r] = local_base0 + r;
    ctl[3 * kMaxM + r] = far0 + r;
}

static unsigned lastkv_word_blocks(size_t words) { return static_cast<unsigned>((words + 255u) / 256u); }

bool launch_lastkv_ring_gather(const RingView& v, uint8_t* dst, uint32_t first, uint32_t n, uint32_t end,
                               LastkvDeviceStream_t stream) {
    if (!lastkv_ring_args_valid(v, dst, n)) return false;
    const uint32_t words = v.row_bytes / 8u;
    lastkv_ring_gather_kernel<<<lastkv_word_blocks(size_t(n) * words), 256, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(v.ring), reinterpret_cast<const uint64_t*>(v.undo),
        reinterpret_cast<uint64_t*>(dst), first, n, end, v.undo_rows, words);
    return true;
}

bool launch_lastkv_ring_commit(const RingView& v, const uint8_t* src, uint32_t past, uint32_t n,
                               LastkvDeviceStream_t stream) {
    if (!lastkv_ring_args_valid(v, src, n) || n > kRingRows || n > v.undo_rows) return false;
    const uint32_t words = v.row_bytes / 8u;
    lastkv_ring_commit_kernel<<<lastkv_word_blocks(size_t(n) * words), 256, 0, stream>>>(
        reinterpret_cast<uint64_t*>(v.ring), reinterpret_cast<uint64_t*>(v.undo),
        reinterpret_cast<const uint64_t*>(src), past, n, v.undo_rows, words);
    return true;
}

bool launch_lastkv_ring_restore(const RingView& v, uint32_t lo, uint32_t hi, LastkvDeviceStream_t stream) {
    const uint32_t n = hi > lo ? hi - lo : 0u;
    if (!lastkv_ring_args_valid(v, v.ring, n) || n > kRingRows || n > v.undo_rows) return false;
    const uint32_t words = v.row_bytes / 8u;
    lastkv_ring_restore_kernel<<<lastkv_word_blocks(size_t(n) * words), 256, 0, stream>>>(
        reinterpret_cast<uint64_t*>(v.ring), reinterpret_cast<const uint64_t*>(v.undo), lo, n, v.undo_rows, words);
    return true;
}

bool launch_lastkv_copy_bytes(uint8_t* dst, const uint8_t* src, size_t bytes, LastkvDeviceStream_t stream) {
    if (!dst || !src || bytes == 0 || (bytes & 7u)) return false;
    lastkv_copy_words_kernel<<<lastkv_word_blocks(bytes / 8u), 256, 0, stream>>>(
        reinterpret_cast<uint64_t*>(dst), reinterpret_cast<const uint64_t*>(src), bytes / 8u);
    return true;
}

void launch_lastkv_group_rows(int32_t* ctl, int n, int local_len, int local_base0, int far0,
                              LastkvDeviceStream_t stream) {
    lastkv_group_rows_kernel<<<1, kMaxM, 0, stream>>>(ctl, n, local_len, local_base0, far0);
}
}

#endif

#if defined(__HIP_PLATFORM_AMD__)

namespace hf::nemochonk::lastkv {
namespace {

// BF16 bits -> f32: exact widening (BF16 is the upper half of FP32). No library intrinsics so
// the device value equals lastkv::bf16_to_f32 bit for bit.
__device__ __forceinline__ float bf16_bits_f32(uint32_t b) noexcept {
    return __uint_as_float(b << 16);
}

} // namespace

// One thread = 4 consecutive outputs (row r, cols [4c, 4c+4)); 64 threads per row, 4 rows per
// 256-thread block. Per k: one wave-uniform f32 read of X[r][k] and one coalesced 8-byte uint2
// read of B[k][4c .. 4c+3] (32 consecutive lanes touch 256 contiguous bytes of one B row).
// Accumulation is one sequential IEEE-FMA chain per output in rising k and is never
// reassociated, so lastkv::cpu_project_rows (std::fmaf, rising k) is bit-exact on the device.
__global__ void __launch_bounds__(256)
lastkv_project_kernel(const float* __restrict__ x,
                      const uint16_t* __restrict__ b,
                      float* __restrict__ y,
                      int rows) noexcept {
    const int t = blockIdx.x * 256 + threadIdx.x;
    const int r = t >> 6;         // 64 output groups per row
    const int c = (t & 63) << 2;  // column base, multiple of 4 -> uint2 aligned
    if (r >= rows) return;
    const float* __restrict__ xr = x + static_cast<size_t>(r) * 256;
    const uint16_t* __restrict__ br = b + c;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 4
    for (int k = 0; k < 256; ++k, ++xr, br += 256) {
        const float a = *xr;
        const uint2 raw = *reinterpret_cast<const uint2*>(br);
        a0 = fmaf(a, bf16_bits_f32(raw.x & 0xffffu), a0);
        a1 = fmaf(a, bf16_bits_f32(raw.x >> 16), a1);
        a2 = fmaf(a, bf16_bits_f32(raw.y & 0xffffu), a2);
        a3 = fmaf(a, bf16_bits_f32(raw.y >> 16), a3);
    }
    float* __restrict__ yr = y + static_cast<size_t>(r) * 256 + c;
    yr[0] = a0;
    yr[1] = a1;
    yr[2] = a2;
    yr[3] = a3;
}

// Wave-121 Track C: indexer query projection Q_idx_donor = X_idx @ M_idx^T (M_idx pre-transposed by
// the host pack). Same scheme as above at D=128: one wave32 per row, 8 rows per 256-thread block,
// one sequential IEEE-FMA chain per output (host mirror: lastkv_v2::cpu_project_rows_f32_bf16).
__global__ void __launch_bounds__(256)
lastkv_project_128_kernel(const float* __restrict__ x,
                          const uint16_t* __restrict__ b,
                          float* __restrict__ y,
                          int rows) noexcept {
    const int t = blockIdx.x * 256 + threadIdx.x;
    const int r = t >> 5;
    const int c = (t & 31) << 2;
    if (r >= rows) return;
    const float* __restrict__ xr = x + static_cast<size_t>(r) * 128;
    const uint16_t* __restrict__ br = b + c;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 4
    for (int k = 0; k < 128; ++k, ++xr, br += 128) {
        const float a = *xr;
        const uint2 raw = *reinterpret_cast<const uint2*>(br);
        a0 = fmaf(a, bf16_bits_f32(raw.x & 0xffffu), a0);
        a1 = fmaf(a, bf16_bits_f32(raw.x >> 16), a1);
        a2 = fmaf(a, bf16_bits_f32(raw.y & 0xffffu), a2);
        a3 = fmaf(a, bf16_bits_f32(raw.y >> 16), a3);
    }
    float* __restrict__ yr = y + static_cast<size_t>(r) * 128 + c;
    yr[0] = a0;
    yr[1] = a1;
    yr[2] = a2;
    yr[3] = a3;
}

// Wave-121 Track C: FP32 online-LSE merge, FP64 inside (nemochonk_lastkv_lse.cuh, shared with the
// host mirror lastkv::cpu_merge_rows). Grid as in lastkv_project_kernel: 4 columns per thread. No
// __restrict__: o_out may alias an input because each thread reads its elements before writing them.
__global__ void __launch_bounds__(256)
lastkv_online_lse_merge_kernel(MergeArgs a, FarLseBias bias, int rows) noexcept {
    const int t = blockIdx.x * 256 + threadIdx.x;
    const int r = t >> 6;
    const int c = (t & 63) << 2;
    if (r >= rows) return;
    const MergeRow w = merge_row(a.lse_local[r], a.lse_donor[r], bias.head[r & 15]);
    const size_t off = static_cast<size_t>(r) * 256 + c;
    const float4 ol = *reinterpret_cast<const float4*>(a.o_local + off);
    const float4 od = *reinterpret_cast<const float4*>(a.o_donor + off);
    *reinterpret_cast<float4*>(a.o_out + off) =
        make_float4(merge_value(w, ol.x, od.x), merge_value(w, ol.y, od.y),
                    merge_value(w, ol.z, od.z), merge_value(w, ol.w, od.w));
    if (c == 0) a.lse_out[r] = w.lse;
}

} // namespace hf::nemochonk::lastkv

bool hf::nemochonk::lastkv::launch_lastkv_project(
    const float* x, const std::uint16_t* b, float* y, int rows, LastkvDeviceStream_t stream) {
    if (!lastkv_project_args_valid(x, b, y, rows)) return false;
    // rows * 64 output groups / 256 threads = ceil(rows / 4) blocks; rows <= 256 -> <= 64 blocks.
    const unsigned blocks = (static_cast<unsigned>(rows) * 64u + 255u) / 256u;
    lastkv_project_kernel<<<blocks, 256, 0, stream>>>(x, b, y, rows);
    return true;
}

bool hf::nemochonk::lastkv::launch_lastkv_project_128(
    const float* x, const std::uint16_t* b, float* y, int rows, LastkvDeviceStream_t stream) {
    if (!lastkv_project_128_args_valid(x, b, y, rows)) return false;
    const unsigned blocks = (static_cast<unsigned>(rows) + 7u) / 8u;
    lastkv_project_128_kernel<<<blocks, 256, 0, stream>>>(x, b, y, rows);
    return true;
}

bool hf::nemochonk::lastkv::launch_lastkv_online_lse_merge(
    const MergeArgs& args, const FarLseBias& bias, int rows, LastkvDeviceStream_t stream) {
    if (!lastkv_merge_args_valid(args, rows)) return false;
    const unsigned blocks = (static_cast<unsigned>(rows) + 3u) / 4u;
    lastkv_online_lse_merge_kernel<<<blocks, 256, 0, stream>>>(args, bias, rows);
    return true;
}

#else
// CUDA / CPU fallback: these kernels are HIP-only (gfx1100 production target).
bool hf::nemochonk::lastkv::launch_lastkv_project(
    const float* x, const std::uint16_t* b, float* y, int rows, LastkvDeviceStream_t stream) {
    (void)x; (void)b; (void)y; (void)rows; (void)stream;
    return false;
}
bool hf::nemochonk::lastkv::launch_lastkv_project_128(
    const float* x, const std::uint16_t* b, float* y, int rows, LastkvDeviceStream_t stream) {
    (void)x; (void)b; (void)y; (void)rows; (void)stream;
    return false;
}
bool hf::nemochonk::lastkv::launch_lastkv_online_lse_merge(
    const MergeArgs& args, const FarLseBias& bias, int rows, LastkvDeviceStream_t stream) {
    (void)args; (void)bias; (void)rows; (void)stream;
    return false;
}
#endif
