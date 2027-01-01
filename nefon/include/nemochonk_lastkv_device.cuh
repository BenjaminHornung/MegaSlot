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
#include <cstddef>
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

// v2.1 reserves all 64 rows (16 tokens x 4 indexer heads, 32 KiB).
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

// Wave-123 Track A: one consumer ring plus its undo ring (nemochonk_lastkv_reclaim.hpp). Rows are opaque
// 8-byte words, so KV (256 B) and idx (72 B) rows share the kernels.
struct RingView {
    std::uint8_t* ring = nullptr;  // kRingRows rows
    std::uint8_t* undo = nullptr;  // undo_rows rows
    std::uint32_t undo_rows = 0;
    std::uint32_t row_bytes = 0;
};

constexpr bool lastkv_ring_args_valid(const RingView& v, const void* rows, std::uint32_t n) noexcept {
    return v.ring != nullptr && v.undo != nullptr && v.undo_rows > 0 && v.row_bytes > 0 &&
           (v.row_bytes & 7u) == 0u && rows != nullptr && n > 0;
}

#if NEFON_LASTKV_DEVICE_HAS_GPU
// GPU builds: defined in csrc/nemochonk/nemochonk_lastkv_device.cu.
// dst[i] = logical row first + i, for a ring that holds the rows below `end`.
bool launch_lastkv_ring_gather(const RingView& v, std::uint8_t* dst, std::uint32_t first, std::uint32_t n,
                               std::uint32_t end, LastkvDeviceStream_t stream);
// Stores src[i] as logical row past + i; each replaced row moves to the undo ring. n <= min(undo, ring).
bool launch_lastkv_ring_commit(const RingView& v, const std::uint8_t* src, std::uint32_t past, std::uint32_t n,
                               LastkvDeviceStream_t stream);
// Copies logical rows [lo, hi) from the undo ring back into the ring.
bool launch_lastkv_ring_restore(const RingView& v, std::uint32_t lo, std::uint32_t hi, LastkvDeviceStream_t stream);
// Plain row copy between two non-overlapping buffers (slot fork).
bool launch_lastkv_copy_bytes(std::uint8_t* dst, const std::uint8_t* src, std::size_t bytes,
                              LastkvDeviceStream_t stream);
// ctl = [n local lengths | n zero prefixes | n local base rows | n far lengths], each kMaxM entries apart.
void launch_lastkv_group_rows(std::int32_t* ctl, int n, int local_len, int local_base0, int far0,
                              LastkvDeviceStream_t stream);
void launch_lastkv_lengths(int32_t* lengths, int local, int far, LastkvDeviceStream_t stream);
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
