#pragma once
// Wave-120 Track A: LastKV consumer projection launcher.
//
//   Y[rows, 256] f32 = X[rows, 256] f32  x  B[256, 256] BF16 (row-major [k][n])
//
// Used for Q_past = Q @ M_k^T (m_k pre-transposed on the host so the device sees opB=N) and
// O_proj = O_donor @ M_v. Inputs and outputs are in the UNROTATED basis; EDEN KEY1/VAL1
// handling stays inside the K4V2 MQA kernel (layer_idx = donor qo), so this kernel never
// rotates or unrotates anything (no double-unrotate).
//
// Graph-capture safe: stream parameter, no sync, no allocation, fixed pointers; reads X and B,
// writes Y only. The accumulation is one sequential IEEE-FMA chain per output in rising k, which
// lastkv::cpu_project_rows mirrors bit-exactly for the init-time self-check.
//
// Repo invariant: the __global__ kernel is defined ONLY in
// csrc/nemochonk/nemochonk_lastkv_device.cu (sole TU allowed to launch it).

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define NEFON_LASTKV_DEVICE_HAS_GPU 1
#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
using LastkvDeviceStream_t = hipStream_t;
#else
#include <cuda_runtime.h>
using LastkvDeviceStream_t = cudaStream_t;
#endif
#else
#define NEFON_LASTKV_DEVICE_HAS_GPU 0
using LastkvDeviceStream_t = void*;
#endif

namespace hf::nemochonk::lastkv {

inline constexpr int kProjectMaxRows = 256;  // kMaxM(16) * kHeads(16)

// Argument contract shared by the GPU launcher and the CPU-only stub test.
constexpr bool lastkv_project_args_valid(const float* x, const std::uint16_t* b, const float* y,
                                         int rows) noexcept {
    return x != nullptr && b != nullptr && y != nullptr && rows > 0 && rows <= kProjectMaxRows &&
           (reinterpret_cast<std::uintptr_t>(b) & 7u) == 0u;  // uint2 loads
}

#if NEFON_LASTKV_DEVICE_HAS_GPU
// GPU builds: defined in csrc/nemochonk/nemochonk_lastkv_device.cu.
// Returns false without launching when lastkv_project_args_valid fails.
bool launch_lastkv_project(const float* x, const std::uint16_t* b, float* y, int rows,
                            LastkvDeviceStream_t stream);
#else
inline bool launch_lastkv_project(const float* x, const std::uint16_t* b, float* y, int rows,
                                  LastkvDeviceStream_t stream) {
    (void)x; (void)b; (void)y; (void)rows; (void)stream;
    return false;
}
#endif

} // namespace hf::nemochonk::lastkv
