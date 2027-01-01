// ============================================================================
// Wave-120 Track A: LastKV consumer projection — sole kernel definition TU
// ============================================================================
// Sole TU that defines and launches lastkv_project_kernel (repo invariant: no raw __global__
// launches across translation units). See nemochonk_lastkv_device.cuh for the contract:
//   Y[rows,256] f32 = X[rows,256] f32 x B[256,256] BF16 ([k][n])
// Unrotated basis in and out; EDEN rotation/unrotation stays inside the K4V2 MQA kernel.
// Graph-safe: stream param, no sync, zero heap. Opt-in via NEFON_LASTKV_DEVICE_ENABLE=1 (default
// off); the launcher is only called from NemoChonkEngine init (self-check) and, once Wave-121
// lifts the routing gate, from run_mixer consumer layers.
//
// Offline ISA verification (no GPU execution; see scratch/w120_rocket report for the census):
//   compiled with the exact production gfx1100 FLAGS from builds/megaslot-w67/build.ninja
//   (nemochonk_kernels.cu.o block), unbundled with clang-offload-bundler, notes read with
//   llvm-readelf -n: VGPR_SPILL_COUNT = 0 and SGPR_SPILL_COUNT = 0 on this kernel.
// ============================================================================

#include "nemochonk_lastkv_device.cuh"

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

} // namespace hf::nemochonk::lastkv

bool hf::nemochonk::lastkv::launch_lastkv_project(
    const float* x, const std::uint16_t* b, float* y, int rows, LastkvDeviceStream_t stream) {
    if (!lastkv_project_args_valid(x, b, y, rows)) return false;
    // rows * 64 output groups / 256 threads = ceil(rows / 4) blocks; rows <= 256 -> <= 64 blocks.
    const unsigned blocks = (static_cast<unsigned>(rows) * 64u + 255u) / 256u;
    lastkv_project_kernel<<<blocks, 256, 0, stream>>>(x, b, y, rows);
    return true;
}

#else
// CUDA / CPU fallback: this kernel is HIP-only (gfx1100 production target).
bool hf::nemochonk::lastkv::launch_lastkv_project(
    const float* x, const std::uint16_t* b, float* y, int rows, LastkvDeviceStream_t stream) {
    (void)x; (void)b; (void)y; (void)rows; (void)stream;
    return false;
}
#endif
