#pragma once
// ============================================================================
// Wave-83 Track 5: M=1 MTP Epilogue Norm Tail (NEFON_MTP_GRAPH_OPT=1)
//
// Fuses the 1-CTA RMSNorm kernels that sit directly behind single M=1 EXL3
// projections in emit_mtp_step_body() into the last-arriving blk128 workgroup
// of exl3_splitk_m1_mtp_tail_kernel:
//   - DualNorm: mtp_linear (y=d_mtp_res_) -> dual_rmsnorm(d_mtp_normed_, d_mtp_sc_in_)
//   - AddNorm:  wo (y=d_sublayer_y_)      -> add_rmsnorm(d_mtp_res_, d_sublayer_y_, d_mtp_normed_)
//   - Add2Norm: shexp_w2 (y=d_shexp_out_) -> add2_rmsnorm(d_mtp_res_, d_shexp_out_, d_routed_out_, d_mtp_hidden_)
//
// Pure C++ header (no CUDA/HIP headers required). Exact float4 reduction order
// matches dual_rmsnorm_f32_kernel, add_rmsnorm_f32_kernel, and add2_rmsnorm_f32_kernel
// (0-ULP bit-exact for aligned H <= 4096, H % 4 == 0).
// ============================================================================
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hf {

enum class MtpNormTailMode : int32_t {
    None = 0,
    DualNorm = 1, // x=res_or_x (read), out1=norm(x,w1), optional out2=norm(x,w2)
    AddNorm = 2,  // res_or_x += addend (r/w), out1=norm(res_or_x,w1)
    Add2Norm = 3, // res_or_x += (addend + extra) (r/w), out1=norm(res_or_x,w1)
};

struct alignas(8) MtpNormTail {
    float* res_or_x = nullptr;      // offset 0:  Read (DualNorm) or Read+Write (AddNorm/Add2Norm)
    const float* addend = nullptr;  // offset 8:  Read (AddNorm/Add2Norm)
    const float* extra = nullptr;   // offset 16: Read (Add2Norm)
    const float* norm_w1 = nullptr; // offset 24: Read (optional)
    const float* norm_w2 = nullptr; // offset 32: Read (optional, DualNorm only)
    float* out1 = nullptr;          // offset 40: Write
    float* out2 = nullptr;          // offset 48: Write (optional, DualNorm only)
    int32_t H = 0;                  // offset 56
    float eps = 0.0f;               // offset 60
    int32_t mode = 0;               // offset 64 (MtpNormTailMode)
    int32_t pad = 0;                // offset 68
};

static_assert(sizeof(MtpNormTail) == 72, "MtpNormTail ABI size mismatch");
static_assert(offsetof(MtpNormTail, res_or_x) == 0);
static_assert(offsetof(MtpNormTail, addend) == 8);
static_assert(offsetof(MtpNormTail, extra) == 16);
static_assert(offsetof(MtpNormTail, norm_w1) == 24);
static_assert(offsetof(MtpNormTail, norm_w2) == 32);
static_assert(offsetof(MtpNormTail, out1) == 40);
static_assert(offsetof(MtpNormTail, out2) == 48);
static_assert(offsetof(MtpNormTail, H) == 56);
static_assert(offsetof(MtpNormTail, eps) == 60);
static_assert(offsetof(MtpNormTail, mode) == 64);

namespace mtp_tail_meta {
inline constexpr size_t kResOrXOff = 0;
inline constexpr size_t kAddendOff = 8;
inline constexpr size_t kExtraOff = 16;
inline constexpr size_t kNormW1Off = 24;
inline constexpr size_t kNormW2Off = 32;
inline constexpr size_t kOut1Off = 40;
inline constexpr size_t kOut2Off = 48;
inline constexpr size_t kHOff = 56;
inline constexpr size_t kModeOff = 64;
inline constexpr size_t kStructBytes = 72;
} // namespace mtp_tail_meta

// Exact CPU mirror of the 8-warp (256-thread) float4 reduction tree in
// dual_rmsnorm_f32_kernel / add_rmsnorm_f32_kernel / add2_rmsnorm_f32_kernel.
inline bool run_mtp_norm_tail_cpu(const MtpNormTail& t) noexcept {
    if (t.mode == static_cast<int32_t>(MtpNormTailMode::None)) return true;
    if (!t.res_or_x || !t.out1 || t.H <= 0 || t.H > 4096 || (t.H & 3) != 0) return false;
    const int mode = t.mode;
    if (mode == static_cast<int32_t>(MtpNormTailMode::AddNorm) && !t.addend) return false;
    if (mode == static_cast<int32_t>(MtpNormTailMode::Add2Norm) && (!t.addend || !t.extra)) return false;
    if (mode != static_cast<int32_t>(MtpNormTailMode::DualNorm) &&
        mode != static_cast<int32_t>(MtpNormTailMode::AddNorm) &&
        mode != static_cast<int32_t>(MtpNormTailMode::Add2Norm)) return false;

    const int H = t.H;
    const int H4 = H >> 2;
    float warp_sum[8] = {};
    float lane_sq[256] = {};
    float buf[4096] = {};

    for (int tid = 0; tid < 256; ++tid) {
        float sq = 0.0f;
        for (int it = 0; it < 4; ++it) {
            const int idx4 = tid + it * 256;
            if (idx4 < H4) {
                const int d = idx4 << 2;
                float vx[4];
                if (mode == static_cast<int32_t>(MtpNormTailMode::DualNorm)) {
                    for (int c = 0; c < 4; ++c) vx[c] = t.res_or_x[d + c];
                } else if (mode == static_cast<int32_t>(MtpNormTailMode::AddNorm)) {
                    for (int c = 0; c < 4; ++c) {
                        vx[c] = t.res_or_x[d + c] + t.addend[d + c];
                        t.res_or_x[d + c] = vx[c];
                    }
                } else {
                    for (int c = 0; c < 4; ++c) {
                        vx[c] = t.res_or_x[d + c] + (t.addend[d + c] + t.extra[d + c]);
                        t.res_or_x[d + c] = vx[c];
                    }
                }
                for (int c = 0; c < 4; ++c) buf[d + c] = vx[c];
                sq = std::fmaf(vx[0], vx[0],
                     std::fmaf(vx[1], vx[1],
                     std::fmaf(vx[2], vx[2],
                     std::fmaf(vx[3], vx[3], sq))));
            }
        }
        lane_sq[tid] = sq;
    }
    for (int w = 0; w < 8; ++w) {
        float ws[32];
        for (int l = 0; l < 32; ++l) ws[l] = lane_sq[w * 32 + l];
        // Match __shfl_xor_sync(16, 8, 4, 2, 1) tree reduction exactly.
        for (int off = 16; off > 0; off >>= 1) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = ws[l] + ws[l ^ off];
            for (int l = 0; l < 32; ++l) ws[l] = nxt[l];
        }
        warp_sum[w] = ws[0];
    }
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += warp_sum[w];
    const float inv = 1.0f / std::sqrt(tot / static_cast<float>(H) + t.eps);

    for (int d = 0; d < H; ++d) {
        const float n = buf[d] * inv;
        t.out1[d] = t.norm_w1 ? (n * t.norm_w1[d]) : n;
        if (mode == static_cast<int32_t>(MtpNormTailMode::DualNorm) && t.out2) {
            t.out2[d] = t.norm_w2 ? (n * t.norm_w2[d]) : n;
        }
    }
    return true;
}

} // namespace hf
