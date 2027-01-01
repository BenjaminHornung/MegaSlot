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
// Wave-121 Track C adds the two LastKV v2 kernels with the same rules:
//   lastkv_project_128_kernel       Q_idx_donor[rows,128] = X_idx[rows,128] x M_idx^T[128,128] BF16
//   lastkv_online_lse_merge_kernel  exact FP32 merge of the consumer-local and donor-far branch
//
// Repo invariant: the __global__ kernels are defined ONLY in
// csrc/nemochonk/nemochonk_lastkv_device.cu (sole TU allowed to launch it).

#include "nemochonk_lastkv_lse.cuh"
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

// The indexer query is [M * idx_heads, 128]; 64 rows = kMaxM(16) * 4 indexer heads. The contract's
// 8 KiB d_lastkv_idx_proj_ scratch holds only 16 of them (see lastkv::idx_rows_fit_scratch).
inline constexpr int kProjectIdxMaxRows = 64;

constexpr bool lastkv_project_128_args_valid(const float* x, const std::uint16_t* b, const float* y,
                                             int rows) noexcept {
    return x != nullptr && b != nullptr && y != nullptr && rows > 0 && rows <= kProjectIdxMaxRows &&
           (reinterpret_cast<std::uintptr_t>(b) & 7u) == 0u;
}

// far_lse_bias of one consumer layer, passed by value (kernel argument, no device buffer).
struct FarLseBias {
    float head[16] = {};
};

struct MergeArgs {
    const float* o_local = nullptr;    // [rows, 256]
    const float* lse_local = nullptr;  // [rows]
    const float* o_donor = nullptr;    // [rows, 256], already projected by M_v
    const float* lse_donor = nullptr;  // [rows], -inf = empty far branch
    float* o_out = nullptr;            // [rows, 256], may alias o_local or o_donor
    float* lse_out = nullptr;          // [rows], must not alias an LSE input
};

constexpr bool lastkv_merge_args_valid(const MergeArgs& a, int rows) noexcept {
    return a.o_local && a.lse_local && a.o_donor && a.lse_donor && a.o_out && a.lse_out &&
           a.lse_out != a.lse_local && a.lse_out != a.lse_donor && rows > 0 && rows <= kProjectMaxRows;
}

#if NEFON_LASTKV_DEVICE_HAS_GPU
// GPU builds: defined in csrc/nemochonk/nemochonk_lastkv_device.cu.
// Returns false without launching when lastkv_project_args_valid fails.
bool launch_lastkv_project(const float* x, const std::uint16_t* b, float* y, int rows,
                            LastkvDeviceStream_t stream);
bool launch_lastkv_project_128(const float* x, const std::uint16_t* b, float* y, int rows,
                               LastkvDeviceStream_t stream);
// Row r belongs to head r % 16. An illegal row (NaN/+Inf LSE, both branches empty) is written as NaN.
bool launch_lastkv_online_lse_merge(const MergeArgs& args, const FarLseBias& bias, int rows,
                                    LastkvDeviceStream_t stream);
#else
inline bool launch_lastkv_project(const float* x, const std::uint16_t* b, float* y, int rows,
                                  LastkvDeviceStream_t stream) {
    (void)x; (void)b; (void)y; (void)rows; (void)stream;
    return false;
}
inline bool launch_lastkv_project_128(const float* x, const std::uint16_t* b, float* y, int rows,
                                      LastkvDeviceStream_t stream) {
    (void)x; (void)b; (void)y; (void)rows; (void)stream;
    return false;
}
inline bool launch_lastkv_online_lse_merge(const MergeArgs& args, const FarLseBias& bias, int rows,
                                           LastkvDeviceStream_t stream) {
    (void)args; (void)bias; (void)rows; (void)stream;
    return false;
}
#endif

} // namespace hf::nemochonk::lastkv
