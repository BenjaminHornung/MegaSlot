#pragma once
// ============================================================================
// Native-Linux pack / J: the residual update as the tail of the projection in front of it (NEFON_GRAPH_TAIL_FUSION=1)
//
// Behind every projection back to the model width stands wide_res_write_and_dual_read_rmsnorm_f4_fp24_kernel: M workgroups that
// add the result to the residual streams and write the two normalised inputs of the next block. It is tiny, and it costs a
// whole barrier, 72 times per verify pass. exl3_splitk_f32_lds_kernel already finds out which workgroup finishes a column
// block last. The same trick once more finds the workgroup that finishes the whole projection, and that one can do the
// residual update itself. If the MoE branch adds a second summand, its projection counts into the same counter, and
// whichever of the two kernels ends last runs the tail. Nobody ever waits in a loop.
//
// The engine does not know about this. The graph pass in csrc/runtime/graph_any_order.cu fills in the argument below when it
// captures the graph for the second time. Plain C++, no device code in this file.
// ============================================================================
#include <cstddef>
#include <cstdint>

namespace hf {

struct WideResTail {
    uint32_t* arrivals = nullptr;        // counts finished column blocks. nullptr = no tail. First member on purpose: it shares
                                         // a cache line with the other kernel arguments
    uint16_t* streams_hi = nullptr;      // written
    uint8_t*  streams_lo = nullptr;
    float*    out1 = nullptr;
    float*    out2 = nullptr;            // may be nullptr
    const float* update = nullptr;       // read
    const float* extra_update = nullptr; // may be nullptr
    const float* write_logit = nullptr;
    const float* retention_logit = nullptr;
    const float* read_logit1 = nullptr;
    const float* norm_w1 = nullptr;
    const float* read_logit2 = nullptr;
    const float* norm_w2 = nullptr;
    float max_forget = 0.0f;
    float eps = 0.0f;
    int total = 0;                       // column blocks of all projections that feed this update
    int rows = 0;
    int H = 0;                           // kWideResTailH. Read at run time, so the division by H is the one of the old kernel
};

static_assert(offsetof(WideResTail, arrivals) == 0 && offsetof(WideResTail, max_forget) == 104 && sizeof(WideResTail) == 128);

inline constexpr int kWideResTailH = 3072; // the only geometry the tail supports: 4 floats x 256 lanes x 3
inline constexpr int kWideResTailStreams = 3;

} // namespace hf
