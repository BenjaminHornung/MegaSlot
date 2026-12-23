// Standalone CPU reference, parity, gating, NaN-poison & sizing test for Block-1C (W3A-1)
// 2-Stage Horizontal {wq, wk, wv} + Vertical 3-Slot Fused RDNA3 LoRA ("Option A + B").
//
// Compile & run (no GPU required):
//   mkdir -p /tmp/megaslot_b1c_test
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I nefon/include -I nefon/third_party
//       nefon/tests/test_lora_qkv_2stage_cpu.cpp
//       -o /tmp/megaslot_b1c_test/test_lora_qkv_2stage_cpu
//   /tmp/megaslot_b1c_test/test_lora_qkv_2stage_cpu
//
// ASan/UBSan:
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined
//       -fno-omit-frame-pointer -I nefon/include -I nefon/third_party
//       nefon/tests/test_lora_qkv_2stage_cpu.cpp
//       -o /tmp/megaslot_b1c_test/test_lora_qkv_2stage_cpu_asan
//   /tmp/megaslot_b1c_test/test_lora_qkv_2stage_cpu_asan

#define NEFON_RUNTIME_LORA_CPU_ONLY 1
#include "nemochonk_lora_qkv_2stage.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

void check_near(double max_err, double tol, const char* msg) {
    if (std::isfinite(max_err) && max_err < tol) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s (max_abs_err=%.3e >= tol=%.3e)\n", msg, max_err, tol);
    }
}

inline uint16_t f32_to_bf16_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline bool bits_equal_f32(float a, float b) noexcept {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

inline bool is_qnan_f32(float f) noexcept {
    return std::isnan(f);
}

inline bool phase_row_active(uint32_t phase_gate, const uint8_t* flags, int m) noexcept {
    if (phase_gate == 0u || flags == nullptr) return true;
    const uint8_t ph = flags[m];
    return (phase_gate == 1u) ? (ph == 1u) : (ph == 2u);
}

inline float det_rand(uint64_t& state, float amp) noexcept {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t u = static_cast<uint32_t>(state >> 40);
    const float t = static_cast<float>(u) / static_cast<float>(1u << 24);
    return (2.0f * t - 1.0f) * amp;
}

struct CpuSlotDesc {
    std::vector<uint16_t> a_bf16;   // [rank, in_dim]
    std::vector<uint16_t> b_t_bf16; // [rank, out_dim]
    std::vector<float> a_f32;       // bf16-decoded [rank, in_dim]
    std::vector<float> b_f32;       // bf16-decoded [out_dim, rank]
    float scale = 0.0f;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    uint32_t phase_gate = 0u;
    bool present = false;
};

CpuSlotDesc make_slot(
    uint64_t& rng,
    int rank,
    int in_dim,
    int out_dim,
    float scale,
    uint32_t phase_gate,
    float amp_a = 0.06f,
    float amp_b = 0.06f)
{
    CpuSlotDesc d;
    d.present = true;
    d.rank = rank;
    d.in_dim = in_dim;
    d.out_dim = out_dim;
    d.scale = scale;
    d.phase_gate = phase_gate;
    if (rank <= 0) {
        return d;
    }
    const size_t a_n = static_cast<size_t>(rank) * static_cast<size_t>(in_dim);
    const size_t b_n = static_cast<size_t>(rank) * static_cast<size_t>(out_dim);
    d.a_bf16.resize(a_n);
    d.a_f32.resize(a_n);
    d.b_t_bf16.resize(b_n);
    d.b_f32.resize(b_n);
    for (size_t i = 0; i < a_n; ++i) {
        const uint16_t bf = f32_to_bf16_bits(det_rand(rng, amp_a));
        d.a_bf16[i] = bf;
        d.a_f32[i] = bf16_bits_to_f32(bf);
    }
    for (int r = 0; r < rank; ++r) {
        for (int o = 0; o < out_dim; ++o) {
            const uint16_t bf = f32_to_bf16_bits(det_rand(rng, amp_b));
            d.b_t_bf16[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] = bf;
            d.b_f32[static_cast<size_t>(o) * static_cast<size_t>(rank) + static_cast<size_t>(r)] = bf16_bits_to_f32(bf);
        }
    }
    return d;
}

// Sequential FP64 reference across 3 slots (phase-gate & early-stop aware).
void run_fp64_reference(
    const std::array<const CpuSlotDesc*, 3>& slots,
    const float* x,
    double* y_ref,
    int M,
    int in_dim,
    int out_dim,
    int y_stride,
    const uint8_t* flags,
    int32_t early_stop = 0)
{
    if (early_stop != 0) return;
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    for (int s = 0; s < 3; ++s) {
        const CpuSlotDesc* d = slots[static_cast<size_t>(s)];
        if (!d || !d->present || d->rank <= 0 || d->scale == 0.0f) continue;
        std::vector<double> h(static_cast<size_t>(d->rank), 0.0);
        for (int m = 0; m < M; ++m) {
            if (!phase_row_active(d->phase_gate, flags, m)) continue;
            const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(in_dim);
            for (int r = 0; r < d->rank; ++r) {
                double acc = 0.0;
                const size_t ro = static_cast<size_t>(r) * static_cast<size_t>(in_dim);
                for (int i = 0; i < in_dim; ++i) {
                    acc += static_cast<double>(d->a_f32[ro + static_cast<size_t>(i)]) *
                           static_cast<double>(xr[i]);
                }
                h[static_cast<size_t>(r)] = static_cast<double>(d->scale) * acc;
            }
            double* yr = y_ref + static_cast<size_t>(m) * static_cast<size_t>(eff_stride);
            for (int o = 0; o < out_dim; ++o) {
                double acc = 0.0;
                const size_t oo = static_cast<size_t>(o) * static_cast<size_t>(d->rank);
                for (int r = 0; r < d->rank; ++r) {
                    acc += static_cast<double>(d->b_f32[oo + static_cast<size_t>(r)]) *
                           h[static_cast<size_t>(r)];
                }
                yr[o] += acc;
            }
        }
    }
}

struct TargetDesc {
    int slot_idx = -1;
    std::array<const CpuSlotDesc*, 3> slots = {nullptr, nullptr, nullptr};
    float* y = nullptr;
    int out_dim = 0;
    int y_stride = 0;
};

struct LaunchStats {
    int stage1_ctas = 0;
    int stage2_ctas = 0;
    bool used_fallback = false;
};

// Exact CPU mirror of Block-1C (Stage 1 + Stage 2 + fallback path).
template <int NumSlots, int MaxM>
LaunchStats mirror_qkv_2stage_exec(
    const std::array<TargetDesc, 3>& targets,
    const float* x,
    int M,
    int in_dim,
    float* d_tmp,
    int max_rank,
    const uint8_t* flags,
    int32_t early_stop,
    bool force_scalar_stage1 = false)
{
    LaunchStats st{};
    const bool act[3] = {
        targets[0].slot_idx >= 0 && targets[0].y != nullptr && targets[0].out_dim > 0,
        targets[1].slot_idx >= 0 && targets[1].y != nullptr && targets[1].out_dim > 0,
        targets[2].slot_idx >= 0 && targets[2].y != nullptr && targets[2].out_dim > 0,
    };
    const int r_cnt[3] = {act[0] ? max_rank : 0, act[1] ? max_rank : 0, act[2] ? max_rank : 0};
    const int b_cnt[3] = {
        act[0] ? hf::nemochonk::lora_qkv_2stage_stage2_blocks(targets[0].out_dim) : 0,
        act[1] ? hf::nemochonk::lora_qkv_2stage_stage2_blocks(targets[1].out_dim) : 0,
        act[2] ? hf::nemochonk::lora_qkv_2stage_stage2_blocks(targets[2].out_dim) : 0,
    };
    st.stage1_ctas = r_cnt[0] + r_cnt[1] + r_cnt[2];
    st.stage2_ctas = b_cnt[0] + b_cnt[1] + b_cnt[2];
    if (st.stage1_ctas == 0 || st.stage2_ctas == 0 || early_stop != 0) {
        return st;
    }

    const int m_cnt = std::min(MaxM, M);
    const bool vec4_ok = !force_scalar_stage1 && ((in_dim & 3) == 0);
    constexpr int kThreads1 = hf::nemochonk::kLoraQkv2Stage1Threads;
    constexpr int kWarp = hf::nemochonk::kLoraQkv2StageWarpWidth;
    constexpr int kNumWarps = hf::nemochonk::kLoraQkv2Stage1NumWarps;
    constexpr int kBT = hf::nemochonk::kLoraQkv2Stage2Threads;

    // ------------------------------------------------------------------------
    // Stage 1: grid.x = r_q + r_k + r_v
    // ------------------------------------------------------------------------
    for (int bx = 0; bx < st.stage1_ctas; ++bx) {
        int t = 2, r = bx - (r_cnt[0] + r_cnt[1]);
        if (bx < r_cnt[0]) {
            t = 0; r = bx;
        } else if (bx < r_cnt[0] + r_cnt[1]) {
            t = 1; r = bx - r_cnt[0];
        }
        const TargetDesc& tgt = targets[static_cast<size_t>(t)];
        std::array<uint32_t, NumSlots> active_mask{};
        uint32_t union_mask = 0u;
        for (int s = 0; s < NumSlots; ++s) {
            const CpuSlotDesc* d = tgt.slots[static_cast<size_t>(s)];
            if (d && d->present && d->rank > r && d->rank <= max_rank &&
                d->scale != 0.0f &&
                (d->in_dim <= 0 || d->in_dim == in_dim) &&
                (d->out_dim <= 0 || d->out_dim == tgt.out_dim)) {
                uint32_t mk = 0u;
                for (int ml = 0; ml < m_cnt; ++ml) {
                    if (phase_row_active(d->phase_gate, flags, ml)) mk |= (1u << ml);
                }
                active_mask[static_cast<size_t>(s)] = mk;
                union_mask |= mk;
            }
        }
        if (union_mask == 0u) {
            for (int ml = 0; ml < m_cnt; ++ml) {
                for (int s = 0; s < NumSlots; ++s) {
                    d_tmp[hf::nemochonk::lora_qkv_2stage_tmp_index(t, s, ml, r, NumSlots, M, max_rank)] = 0.0f;
                }
            }
            continue;
        }

        // LDS: sh_red[NumSlots][MaxM][kNumWarps] (poisoned with NaN)
        std::vector<float> sh_red(
            static_cast<size_t>(NumSlots) * static_cast<size_t>(MaxM) * static_cast<size_t>(kNumWarps),
            std::numeric_limits<float>::quiet_NaN());
        auto sh_at = [&](int s, int ml, int w) -> float& {
            return sh_red[(static_cast<size_t>(s) * static_cast<size_t>(MaxM) + static_cast<size_t>(ml)) *
                          static_cast<size_t>(kNumWarps) + static_cast<size_t>(w)];
        };

        for (int s = 0; s < NumSlots; ++s) {
            const uint32_t mk = active_mask[static_cast<size_t>(s)];
            if (mk == 0u) continue;
            const CpuSlotDesc* d = tgt.slots[static_cast<size_t>(s)];

            for (int warp_id = 0; warp_id < kNumWarps; ++warp_id) {
                std::array<std::array<float, kWarp>, MaxM> lane_acc{};
                for (int lane = 0; lane < kWarp; ++lane) {
                    const int tid = warp_id * kWarp + lane;
                    if (vec4_ok) {
                        const int n4 = in_dim >> 2;
                        for (int i4 = tid; i4 < n4; i4 += kThreads1) {
                            const size_t ba = static_cast<size_t>(r) * static_cast<size_t>(in_dim) +
                                              static_cast<size_t>(i4 * 4);
                            const float a0 = bf16_bits_to_f32(d->a_bf16[ba]);
                            const float a1 = bf16_bits_to_f32(d->a_bf16[ba + 1]);
                            const float a2 = bf16_bits_to_f32(d->a_bf16[ba + 2]);
                            const float a3 = bf16_bits_to_f32(d->a_bf16[ba + 3]);
                            for (int ml = 0; ml < MaxM; ++ml) {
                                if ((mk & (1u << ml)) != 0u) {
                                    const size_t bx_off = static_cast<size_t>(ml) * static_cast<size_t>(in_dim) +
                                                          static_cast<size_t>(i4 * 4);
                                    float acc = lane_acc[static_cast<size_t>(ml)][static_cast<size_t>(lane)];
                                    acc += a0 * x[bx_off];
                                    acc += a1 * x[bx_off + 1];
                                    acc += a2 * x[bx_off + 2];
                                    acc += a3 * x[bx_off + 3];
                                    lane_acc[static_cast<size_t>(ml)][static_cast<size_t>(lane)] = acc;
                                }
                            }
                        }
                    } else {
                        for (int i = tid; i < in_dim; i += kThreads1) {
                            const float av = bf16_bits_to_f32(
                                d->a_bf16[static_cast<size_t>(r) * static_cast<size_t>(in_dim) + static_cast<size_t>(i)]);
                            for (int ml = 0; ml < MaxM; ++ml) {
                                if ((mk & (1u << ml)) != 0u) {
                                    const float xv = x[static_cast<size_t>(ml) * static_cast<size_t>(in_dim) + static_cast<size_t>(i)];
                                    lane_acc[static_cast<size_t>(ml)][static_cast<size_t>(lane)] += av * xv;
                                }
                            }
                        }
                    }
                }
                // Strictly width-32 shfl_down tree
                for (int ml = 0; ml < MaxM; ++ml) {
                    if ((mk & (1u << ml)) != 0u) {
                        std::array<float, kWarp> reg = lane_acc[static_cast<size_t>(ml)];
                        for (int off = 16; off > 0; off >>= 1) {
                            for (int lane = 0; lane + off < kWarp; ++lane) {
                                reg[static_cast<size_t>(lane)] += reg[static_cast<size_t>(lane + off)];
                            }
                        }
                        sh_at(s, ml, warp_id) = reg[0];
                    }
                }
            }
        }

        // Single CTA-uniform __syncthreads() happens here.
        for (int ml = 0; ml < m_cnt; ++ml) {
            const uint32_t bit = (1u << ml);
            for (int s = 0; s < NumSlots; ++s) {
                const size_t dst = hf::nemochonk::lora_qkv_2stage_tmp_index(t, s, ml, r, NumSlots, M, max_rank);
                if ((active_mask[static_cast<size_t>(s)] & bit) != 0u) {
                    float sum = 0.0f;
                    for (int w = 0; w < kNumWarps; ++w) sum += sh_at(s, ml, w);
                    d_tmp[dst] = tgt.slots[static_cast<size_t>(s)]->scale * sum;
                } else {
                    d_tmp[dst] = 0.0f;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 2: grid.x = blocks_q + blocks_k + blocks_v (BT = 64)
    // ------------------------------------------------------------------------
    for (int bx = 0; bx < st.stage2_ctas; ++bx) {
        int t = 2, local_b = bx - (b_cnt[0] + b_cnt[1]);
        if (bx < b_cnt[0]) {
            t = 0; local_b = bx;
        } else if (bx < b_cnt[0] + b_cnt[1]) {
            t = 1; local_b = bx - b_cnt[0];
        }
        const TargetDesc& tgt = targets[static_cast<size_t>(t)];
        const int eff_stride = (tgt.y_stride > 0) ? tgt.y_stride : tgt.out_dim;

        std::array<uint32_t, NumSlots> active_mask{};
        uint32_t union_mask = 0u;
        for (int s = 0; s < NumSlots; ++s) {
            const CpuSlotDesc* d = tgt.slots[static_cast<size_t>(s)];
            if (d && d->present && d->rank > 0 && d->rank <= max_rank &&
                d->scale != 0.0f &&
                (d->in_dim <= 0 || d->in_dim == in_dim) &&
                (d->out_dim <= 0 || d->out_dim == tgt.out_dim)) {
                uint32_t mk = 0u;
                for (int ml = 0; ml < m_cnt; ++ml) {
                    if (phase_row_active(d->phase_gate, flags, ml)) mk |= (1u << ml);
                }
                active_mask[static_cast<size_t>(s)] = mk;
                union_mask |= mk;
            }
        }
        if (union_mask == 0u) continue;

        for (int tid = 0; tid < kBT; ++tid) {
            const int o = local_b * kBT + tid;
            if (o >= tgt.out_dim) continue;

            std::array<float, MaxM> acc{};
            for (int s = 0; s < NumSlots; ++s) {
                const uint32_t mk = active_mask[static_cast<size_t>(s)];
                if (mk == 0u) continue;
                const CpuSlotDesc* d = tgt.slots[static_cast<size_t>(s)];
                const int rank = d->rank;
                int r = 0;
                for (; r + 3 < rank; r += 4) {
                    const float b0 = bf16_bits_to_f32(d->b_t_bf16[static_cast<size_t>(r) * static_cast<size_t>(tgt.out_dim) + static_cast<size_t>(o)]);
                    const float b1 = bf16_bits_to_f32(d->b_t_bf16[static_cast<size_t>(r + 1) * static_cast<size_t>(tgt.out_dim) + static_cast<size_t>(o)]);
                    const float b2 = bf16_bits_to_f32(d->b_t_bf16[static_cast<size_t>(r + 2) * static_cast<size_t>(tgt.out_dim) + static_cast<size_t>(o)]);
                    const float b3 = bf16_bits_to_f32(d->b_t_bf16[static_cast<size_t>(r + 3) * static_cast<size_t>(tgt.out_dim) + static_cast<size_t>(o)]);
                    for (int ml = 0; ml < MaxM; ++ml) {
                        if ((mk & (1u << ml)) != 0u) {
                            const size_t h0 = hf::nemochonk::lora_qkv_2stage_tmp_index(t, s, ml, r, NumSlots, M, max_rank);
                            acc[static_cast<size_t>(ml)] +=
                                b0 * d_tmp[h0] +
                                b1 * d_tmp[h0 + 1] +
                                b2 * d_tmp[h0 + 2] +
                                b3 * d_tmp[h0 + 3];
                        }
                    }
                }
                for (; r < rank; ++r) {
                    const float bv = bf16_bits_to_f32(d->b_t_bf16[static_cast<size_t>(r) * static_cast<size_t>(tgt.out_dim) + static_cast<size_t>(o)]);
                    for (int ml = 0; ml < MaxM; ++ml) {
                        if ((mk & (1u << ml)) != 0u) {
                            const size_t h0 = hf::nemochonk::lora_qkv_2stage_tmp_index(t, s, ml, r, NumSlots, M, max_rank);
                            acc[static_cast<size_t>(ml)] += bv * d_tmp[h0];
                        }
                    }
                }
            }

            // Exactly ONE y[m * eff_stride + o] += acc[m] RMW per active (m, o).
            for (int ml = 0; ml < MaxM; ++ml) {
                if ((union_mask & (1u << ml)) != 0u) {
                    tgt.y[static_cast<size_t>(ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] +=
                        acc[static_cast<size_t>(ml)];
                }
            }
        }
    }
    return st;
}

LaunchStats dispatch_mirror_qkv_2stage(
    const std::array<TargetDesc, 3>& targets,
    int num_slots,
    const float* x,
    int M,
    int in_dim,
    float* d_tmp,
    int max_rank,
    size_t tmp_capacity_floats,
    const uint8_t* flags,
    int32_t early_stop = 0,
    bool force_scalar_stage1 = false,
    bool env_enabled = true)
{
    if (!hf::nemochonk::lora_qkv_2stage_can_use(
            M, max_rank, num_slots, tmp_capacity_floats, true, env_enabled)) {
        // Mirror per-target fallback (launch_nemochonk_runtime_lora_add_3slot).
        LaunchStats fb{};
        fb.used_fallback = true;
        if (early_stop != 0) return fb;
        for (int t = 0; t < 3; ++t) {
            const TargetDesc& tgt = targets[static_cast<size_t>(t)];
            if (tgt.slot_idx < 0 || !tgt.y || tgt.out_dim <= 0) continue;
            std::vector<hf::nemochonk::LoRACpuRefMatrix> mats(3);
            std::array<const hf::nemochonk::LoRACpuRefMatrix*, 3> mptrs = {nullptr, nullptr, nullptr};
            for (int s = 0; s < num_slots; ++s) {
                const CpuSlotDesc* d = tgt.slots[static_cast<size_t>(s)];
                if (d && d->present && d->rank > 0 && d->scale != 0.0f) {
                    mats[static_cast<size_t>(s)] = {
                        d->a_f32.data(), d->b_f32.data(), d->scale, d->rank, in_dim, tgt.out_dim};
                    mptrs[static_cast<size_t>(s)] = &mats[static_cast<size_t>(s)];
                }
            }
            hf::nemochonk::apply_3slot_lora_cpu_ref(
                mptrs[0], 1.0f, mptrs[1], mptrs[2], x, tgt.y, M, tgt.y_stride);
        }
        return fb;
    }

    if (num_slots == 1) {
        if (M == 1) return mirror_qkv_2stage_exec<1, 1>(targets, x, M, in_dim, d_tmp, max_rank, flags, early_stop, force_scalar_stage1);
        if (M <= 8) return mirror_qkv_2stage_exec<1, 8>(targets, x, M, in_dim, d_tmp, max_rank, flags, early_stop, force_scalar_stage1);
        return mirror_qkv_2stage_exec<1, hf::nemochonk::kLoraQkv2StageMaxM>(targets, x, M, in_dim, d_tmp, max_rank, flags, early_stop, force_scalar_stage1);
    }
    if (M == 1) return mirror_qkv_2stage_exec<3, 1>(targets, x, M, in_dim, d_tmp, max_rank, flags, early_stop, force_scalar_stage1);
    if (M <= 8) return mirror_qkv_2stage_exec<3, 8>(targets, x, M, in_dim, d_tmp, max_rank, flags, early_stop, force_scalar_stage1);
    return mirror_qkv_2stage_exec<3, hf::nemochonk::kLoraQkv2StageMaxM>(targets, x, M, in_dim, d_tmp, max_rank, flags, early_stop, force_scalar_stage1);
}

double check_target_parity_and_padding(
    const std::vector<float>& y_got,
    const std::vector<double>& y_ref,
    const std::vector<float>& y_init,
    int M,
    int out_dim,
    int y_stride,
    const char* pad_msg)
{
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    double max_err = 0.0;
    bool pad_ok = true;
    for (int m = 0; m < M; ++m) {
        for (int o = 0; o < out_dim; ++o) {
            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o);
            const double err = std::fabs(static_cast<double>(y_got[idx]) - y_ref[idx]);
            if (!std::isfinite(err) || err > max_err) max_err = err;
            if (!std::isfinite(y_got[idx])) max_err = std::numeric_limits<double>::infinity();
        }
        for (int o = out_dim; o < eff_stride; ++o) {
            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o);
            if (!bits_equal_f32(y_got[idx], y_init[idx])) pad_ok = false;
        }
    }
    check(pad_ok, pad_msg);
    return max_err;
}

void check_tmp_no_stale_nans(
    const std::vector<float>& d_tmp,
    const std::array<bool, 3>& active,
    int num_slots,
    int M,
    int max_rank,
    const char* msg_active,
    const char* msg_inactive)
{
    bool active_clean = true;
    bool inactive_untouched = true;
    for (int t = 0; t < 3; ++t) {
        for (int s = 0; s < num_slots; ++s) {
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < max_rank; ++r) {
                    const float v = d_tmp[hf::nemochonk::lora_qkv_2stage_tmp_index(t, s, m, r, num_slots, M, max_rank)];
                    if (active[static_cast<size_t>(t)]) {
                        if (is_qnan_f32(v) || !std::isfinite(v)) active_clean = false;
                    } else {
                        if (!is_qnan_f32(v)) inactive_untouched = false;
                    }
                }
            }
        }
    }
    check(active_clean, msg_active);
    check(inactive_untouched, msg_inactive);
}

void test_env_parsing_and_gating() {
    using namespace hf::nemochonk;
    hf::env::unset("NEFON_LORA_QKV_2STAGE");
    check(parse_lora_qkv_2stage_env() == true, "env unset defaults to true");

    hf::env::set("NEFON_LORA_QKV_2STAGE", "0");
    check(parse_lora_qkv_2stage_env() == false, "env NEFON=0 -> false");
    hf::env::set("NEFON_LORA_QKV_2STAGE", "false");
    check(parse_lora_qkv_2stage_env() == false, "env NEFON=false -> false");
    hf::env::set("NEFON_LORA_QKV_2STAGE", "OFF");
    check(parse_lora_qkv_2stage_env() == false, "env NEFON=OFF -> false");
    hf::env::set("NEFON_LORA_QKV_2STAGE", "No");
    check(parse_lora_qkv_2stage_env() == false, "env NEFON=No -> false");
    hf::env::set("NEFON_LORA_QKV_2STAGE", "1");
    check(parse_lora_qkv_2stage_env() == true, "env NEFON=1 -> true");

#if defined(_WIN32)
    _putenv_s("NEFON_LORA_QKV_2STAGE", "1");
    _putenv_s("MEGASLOT_LORA_QKV_2STAGE", "0");
#else
    setenv("NEFON_LORA_QKV_2STAGE", "1", 1);
    setenv("MEGASLOT_LORA_QKV_2STAGE", "0", 1);
#endif
    check(parse_lora_qkv_2stage_env() == false, "MEGASLOT=0 overrides NEFON=1");

#if defined(_WIN32)
    _putenv_s("NEFON_LORA_QKV_2STAGE", "0");
    _putenv_s("MEGASLOT_LORA_QKV_2STAGE", "1");
#else
    setenv("NEFON_LORA_QKV_2STAGE", "0", 1);
    setenv("MEGASLOT_LORA_QKV_2STAGE", "1", 1);
#endif
    check(parse_lora_qkv_2stage_env() == true, "MEGASLOT=1 overrides NEFON=0");
    hf::env::unset("NEFON_LORA_QKV_2STAGE");

    // Gating & capacity checks.
    check(lora_qkv_2stage_can_use(1, 64, 1, 192u, true, true), "can_use 1-slot M=1 r=64 exact");
    check(lora_qkv_2stage_can_use(11, 64, 3, 6336u, true, true), "can_use 3-slot M=11 r=64 exact");
    check(!lora_qkv_2stage_can_use(11, 64, 3, 6335u, true, true), "reject undersized tmp_capacity_floats");
    check(!lora_qkv_2stage_can_use(12, 64, 3, 100000u, true, true), "fallback M=12");
    check(!lora_qkv_2stage_can_use(0, 64, 3, 100000u, true, true), "reject M=0");
    check(!lora_qkv_2stage_can_use(7, 0, 3, 100000u, true, true), "reject max_rank=0");
    check(!lora_qkv_2stage_can_use(7, 64, 2, 100000u, true, true), "reject num_slots=2");
    check(!lora_qkv_2stage_can_use(7, 64, 3, 100000u, false, true), "fallback !coalesced_mtiled");
    check(!lora_qkv_2stage_can_use(7, 64, 3, 100000u, true, false), "fallback env=0");
}

void test_tmp_layout_bijectivity_and_geometry() {
    using namespace hf::nemochonk;
    check(lora_qkv_2stage_tmp_floats(3, 3, 11, 64) == 6336u, "3x3x11x64 == 6336 floats");
    check(lora_qkv_2stage_tmp_bytes(3, 3, 11, 64) == 25344u, "3x3x11x64 == 25344 B (24.75 KiB)");
    check(lora_qkv_2stage_tmp_floats(3, 1, 7, 64) == 1344u, "3x1x7x64 == 1344 floats");
    check(lora_qkv_2stage_tmp_bytes(3, 1, 7, 64) == 5376u, "3x1x7x64 == 5376 B (5.25 KiB <= 6 KiB)");
    check(lora_qkv_2stage_tmp_floats(3, 1, 11, 64) == 2112u, "3x1x11x64 == 2112 floats");
    check(lora_qkv_2stage_tmp_bytes(3, 1, 11, 64) == 8448u, "3x1x11x64 == 8448 B (8.25 KiB)");
    check(lora_qkv_2stage_tmp_floats(0, 3, 11, 64) == 0u, "zero dim -> 0");
    check(lora_qkv_2stage_tmp_floats(2000000000, 2000000000, 2000000000, 64) == ~size_t(0), "overflow -> kMax");

    // Existing engine d_lora_tmp_ at default max_chunk_=512, R=64: 3 * 512 * 64 = 98,304 floats (384 KiB).
    check(3u * 512u * 64u >= lora_qkv_2stage_tmp_floats(3, 3, 11, 64), "engine default d_lora_tmp_ fits 3x3x11x64");
    check(3u * 128u * 64u >= lora_qkv_2stage_tmp_floats(3, 3, 11, 64), "engine min-chunk d_lora_tmp_ fits 3x3x11x64");

    // Bijectivity & non-overlap across every (t, s, m, r).
    const int T = 3, S = 3, M = 11, R = 64;
    const size_t total = lora_qkv_2stage_tmp_floats(T, S, M, R);
    std::vector<uint8_t> seen(total, 0u);
    bool bij = true;
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < S; ++s) {
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < R; ++r) {
                    const size_t idx = lora_qkv_2stage_tmp_index(t, s, m, r, S, M, R);
                    if (idx >= total || seen[idx] != 0u) bij = false;
                    else seen[idx] = 1u;
                }
            }
        }
    }
    for (uint8_t b : seen) {
        if (b != 1u) bij = false;
    }
    check(bij, "d_tmp indexing is exact bijection on [0, T*S*M*R)");

    // Grid CTA geometry & LDS budget.
    check(lora_qkv_2stage_stage1_blocks(64, true, true, true) == 192, "Stage1 QKV r=64 == 192 CTAs");
    check(lora_qkv_2stage_stage1_blocks(64, true, false, true) == 128, "Stage1 QV r=64 == 128 CTAs");
    check(lora_qkv_2stage_stage2_blocks(4096) + lora_qkv_2stage_stage2_blocks(256) + lora_qkv_2stage_stage2_blocks(256) == 72,
          "Stage2 {4096,256,256} BT=64 == 72 CTAs");
    check(lora_qkv_2stage_stage2_blocks(4096) + lora_qkv_2stage_stage2_blocks(2048) + lora_qkv_2stage_stage2_blocks(2048) == 128,
          "Stage2 {4096,2048,2048} BT=64 == 128 CTAs");
    check(lora_qkv_2stage_stage2_blocks(4096, 128) + lora_qkv_2stage_stage2_blocks(256, 128) + lora_qkv_2stage_stage2_blocks(256, 128) == 36,
          "Stage2 {4096,256,256} BT=128 == 36 CTAs");
    check(lora_qkv_2stage_stage2_blocks(4096, 128) + lora_qkv_2stage_stage2_blocks(2048, 128) + lora_qkv_2stage_stage2_blocks(2048, 128) == 64,
          "Stage2 {4096,2048,2048} BT=128 == 64 CTAs");
    check(lora_qkv_2stage_stage1_lds_bytes(1, 11) == 352u, "Stage1 1-slot M=11 LDS == 352 B");
    check(lora_qkv_2stage_stage1_lds_bytes(3, 11) == 1056u, "Stage1 3-slot M=11 LDS == 1056 B");

    // Launch counts (Core v6: 152 targets, 8 DSA groups vs 40 GDP+DSA groups).
    const auto lc_dsa = compute_lora_qkv_2stage_launch_counts(152, 8, 3);
    check(lc_dsa.baseline_2stage_nodes == 912 && lc_dsa.p2b_vertical_3slot_nodes == 304 && lc_dsa.qkv_2stage_nodes == 272,
          "launch counts (152, 8, 3): 912 -> 304 -> 272");
    const auto lc_all = compute_lora_qkv_2stage_launch_counts(152, 40, 3);
    check(lc_all.baseline_2stage_nodes == 912 && lc_all.p2b_vertical_3slot_nodes == 304 && lc_all.qkv_2stage_nodes == 144,
          "launch counts (152, 40, 3): 912 -> 304 -> 144");
    const auto lc_1 = compute_lora_qkv_2stage_launch_counts(152, 40, 1);
    check(lc_1.baseline_2stage_nodes == 304 && lc_1.qkv_2stage_nodes == 144,
          "launch counts (152, 40, 1): 304 -> 144");
}

void test_qkv_matrix_shapes_and_ms() {
    uint64_t rng = 0xB1C020261223AABBULL;
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    struct Case {
        const char* name;
        int in_dim;
        int out_q, out_k, out_v;
        int M;
        int max_rank;
        int r0, r1, r2;
        int num_slots;
        bool strided;
    };

    const std::vector<Case> cases = {
        // {4096, 256, 256} across in_dim in {64, 4096, 4098}, M in {1,2,4,7,8,11,12}, R in {13,32,64}
        {"DSA64 M=1 R=13 1s packed",     64,   4096, 256,  256,  1,  13, 13, 0,  0,  1, false},
        {"DSA64 M=2 R=32 3s packed",     64,   4096, 256,  256,  2,  32, 32, 13, 21, 3, false},
        {"DSA64 M=4 R=64 3s strided",    64,   4096, 256,  256,  4,  64, 64, 32, 13, 3, true},
        {"DSA64 M=7 R=64 1s strided",    64,   4096, 256,  256,  7,  64, 64, 0,  0,  1, true},
        {"DSA64 M=8 R=32 3s packed",     64,   4096, 256,  256,  8,  32, 32, 32, 13, 3, false},
        {"DSA64 M=11 R=64 3s strided",   64,   4096, 256,  256,  11, 64, 64, 13, 32, 3, true},
        {"DSA64 M=12 R=32 3s fallback",  64,   4096, 256,  256,  12, 32, 32, 13, 16, 3, true},
        {"DSA4096 M=7 R=64 3s packed",   4096, 4096, 256,  256,  7,  64, 64, 32, 13, 3, false},
        {"DSA4096 M=11 R=64 1s strided", 4096, 4096, 256,  256,  11, 64, 64, 0,  0,  1, true},
        {"DSA4098 M=4 R=13 3s packed",   4098, 4096, 256,  256,  4,  13, 13, 7,  13, 3, false},
        // {4096, 2048, 2048} across in_dim in {64, 4096, 4098}
        {"GDP64 M=1 R=64 3s strided",    64,   4096, 2048, 2048, 1,  64, 64, 32, 13, 3, true},
        {"GDP64 M=8 R=13 1s packed",     64,   4096, 2048, 2048, 8,  13, 13, 0,  0,  1, false},
        {"GDP4096 M=7 R=64 3s strided",  4096, 4096, 2048, 2048, 7,  64, 64, 32, 13, 3, true},
        {"GDP4098 M=11 R=32 3s packed",  4098, 4096, 2048, 2048, 11, 32, 32, 13, 32, 3, false},
        // Odd out_dim tail blocks (non-multiples of BT=64)
        {"ODD_OUT M=7 R=64 3s strided",  130,  4097, 259,  65,   7,  64, 64, 13, 32, 3, true},
    };

    double worst_err = 0.0;
    for (const auto& c : cases) {
        const int sq_stride = c.strided ? (c.out_q + c.out_k + c.out_v + 17) : 0;
        const int sk_stride = c.strided ? (c.out_q + c.out_k + c.out_v + 17) : 0;
        const int sv_stride = c.strided ? (c.out_q + c.out_k + c.out_v + 17) : 0;

        std::vector<float> x(static_cast<size_t>(c.M) * static_cast<size_t>(c.in_dim));
        for (float& v : x) v = det_rand(rng, 0.7f);

        const int out_dims[3] = {c.out_q, c.out_k, c.out_v};
        const int strides[3] = {sq_stride, sk_stride, sv_stride};
        std::array<std::vector<CpuSlotDesc>, 3> sdesc;
        std::array<std::vector<float>, 3> y_init, y_got, y_cpu_ref;
        std::array<std::vector<double>, 3> y_fp64;
        std::array<TargetDesc, 3> tgts;

        for (int t = 0; t < 3; ++t) {
            sdesc[static_cast<size_t>(t)].resize(3);
            const int rs[3] = {c.r0, c.r1, c.r2};
            for (int s = 0; s < c.num_slots; ++s) {
                sdesc[static_cast<size_t>(t)][static_cast<size_t>(s)] =
                    make_slot(rng, rs[s], c.in_dim, out_dims[t], 0.15f + 0.05f * s, 0u, 0.03f, 0.03f);
            }
            const int eff_s = (strides[t] > 0) ? strides[t] : out_dims[t];
            y_init[static_cast<size_t>(t)].resize(static_cast<size_t>(c.M) * static_cast<size_t>(eff_s));
            for (float& v : y_init[static_cast<size_t>(t)]) v = det_rand(rng, 0.5f);
            // Put distinct sentinel values in padding columns.
            if (strides[t] > out_dims[t]) {
                for (int m = 0; m < c.M; ++m) {
                    for (int o = out_dims[t]; o < eff_s; ++o) {
                        uint32_t bits = 0xDEADBEEFu ^ static_cast<uint32_t>(t * 131 + m * 17 + o);
                        float sentinel = 0.0f;
                        std::memcpy(&sentinel, &bits, sizeof(sentinel));
                        y_init[static_cast<size_t>(t)][static_cast<size_t>(m) * static_cast<size_t>(eff_s) + static_cast<size_t>(o)] = sentinel;
                    }
                }
            }
            y_got[static_cast<size_t>(t)] = y_init[static_cast<size_t>(t)];
            y_cpu_ref[static_cast<size_t>(t)] = y_init[static_cast<size_t>(t)];
            y_fp64[static_cast<size_t>(t)].assign(
                y_init[static_cast<size_t>(t)].begin(), y_init[static_cast<size_t>(t)].end());

            tgts[static_cast<size_t>(t)].slot_idx = t;
            tgts[static_cast<size_t>(t)].y = y_got[static_cast<size_t>(t)].data();
            tgts[static_cast<size_t>(t)].out_dim = out_dims[t];
            tgts[static_cast<size_t>(t)].y_stride = strides[t];
            for (int s = 0; s < c.num_slots; ++s) {
                tgts[static_cast<size_t>(t)].slots[static_cast<size_t>(s)] =
                    (rs[s] > 0) ? &sdesc[static_cast<size_t>(t)][static_cast<size_t>(s)] : nullptr;
            }
        }

        // Poison d_tmp with quiet NaN to catch any stale-memory leak!
        const size_t tmp_cap = hf::nemochonk::lora_qkv_2stage_tmp_floats(3, c.num_slots, c.M, c.max_rank);
        std::vector<float> d_tmp(tmp_cap, qnan);

        const LaunchStats st = dispatch_mirror_qkv_2stage(
            tgts, c.num_slots, x.data(), c.M, c.in_dim, d_tmp.data(), c.max_rank, tmp_cap, nullptr);

        if (c.M > hf::nemochonk::kLoraQkv2StageMaxM) {
            check(st.used_fallback, c.name);
        } else {
            check(!st.used_fallback, c.name);
            check_tmp_no_stale_nans(
                d_tmp, {true, true, true}, c.num_slots, c.M, c.max_rank,
                "active d_tmp has zero stale NaNs", "unused inactive check");
        }

        for (int t = 0; t < 3; ++t) {
            run_fp64_reference(
                tgts[static_cast<size_t>(t)].slots, x.data(), y_fp64[static_cast<size_t>(t)].data(),
                c.M, c.in_dim, out_dims[t], strides[t], nullptr);

            // Also cross-check against sequential apply_3slot_lora_cpu_ref.
            std::vector<hf::nemochonk::LoRACpuRefMatrix> mats(3);
            std::array<const hf::nemochonk::LoRACpuRefMatrix*, 3> mptrs = {nullptr, nullptr, nullptr};
            for (int s = 0; s < c.num_slots; ++s) {
                const CpuSlotDesc* d = tgts[static_cast<size_t>(t)].slots[static_cast<size_t>(s)];
                if (d && d->rank > 0) {
                    mats[static_cast<size_t>(s)] = {d->a_f32.data(), d->b_f32.data(), d->scale, d->rank, c.in_dim, out_dims[t]};
                    mptrs[static_cast<size_t>(s)] = &mats[static_cast<size_t>(s)];
                }
            }
            hf::nemochonk::apply_3slot_lora_cpu_ref(
                mptrs[0], 1.0f, mptrs[1], mptrs[2], x.data(), y_cpu_ref[static_cast<size_t>(t)].data(), c.M, strides[t]);

            const double err64 = check_target_parity_and_padding(
                y_got[static_cast<size_t>(t)], y_fp64[static_cast<size_t>(t)], y_init[static_cast<size_t>(t)],
                c.M, out_dims[t], strides[t], "padding sentinel bit-exact untouched");
            worst_err = std::max(worst_err, err64);
            check_near(err64, 5e-5, "QKV 2-stage vs FP64 parity");

            double err_seq = 0.0;
            const int eff_s = (strides[t] > 0) ? strides[t] : out_dims[t];
            for (int m = 0; m < c.M; ++m) {
                for (int o = 0; o < out_dims[t]; ++o) {
                    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(eff_s) + static_cast<size_t>(o);
                    err_seq = std::max(err_seq, std::fabs(static_cast<double>(y_got[static_cast<size_t>(t)][idx] - y_cpu_ref[static_cast<size_t>(t)][idx])));
                }
            }
            check_near(err_seq, 5e-5, "QKV 2-stage vs sequential CPU ref parity");
        }
    }
    std::printf("  QKV shape/M/R matrix worst max_abs_err = %.3e\n", worst_err);
}

void test_phase_gates_partial_targets_and_slot2_swap() {
    uint64_t rng = 0xCAFE1234567890EFULL;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const int M = 11, in_dim = 128, max_rank = 64;
    const int out_q = 4096, out_k = 256, out_v = 256;
    const std::vector<uint8_t> flags = {0, 1, 1, 2, 0, 2, 1, 0, 2, 1, 2};
    const uint32_t kAll = static_cast<uint32_t>(hf::nemochonk::LoRAPhaseGate::All);
    const uint32_t kThink = static_cast<uint32_t>(hf::nemochonk::LoRAPhaseGate::ThinkOnly);
    const uint32_t kAnswer = static_cast<uint32_t>(hf::nemochonk::LoRAPhaseGate::AnswerOnly);

    std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(in_dim));
    for (float& v : x) v = det_rand(rng, 0.8f);

    // Partial target skip (slot_k = -1), mixed phase gates (0/1/2), and Slot-2 live swap A -> B -> nullptr.
    const CpuSlotDesc q0 = make_slot(rng, 64, in_dim, out_q, 0.20f, kAll);
    const CpuSlotDesc q1 = make_slot(rng, 32, in_dim, out_q, 0.25f, kThink);
    const CpuSlotDesc q2_A = make_slot(rng, 64, in_dim, out_q, 0.30f, kAnswer);
    const CpuSlotDesc q2_B = make_slot(rng, 13, in_dim, out_q, 0.40f, kThink);

    const CpuSlotDesc v0 = make_slot(rng, 32, in_dim, out_v, 0.20f, kThink);
    const CpuSlotDesc v1 = make_slot(rng, 64, in_dim, out_v, 0.15f, kAnswer);
    const CpuSlotDesc v2_A = make_slot(rng, 32, in_dim, out_v, 0.35f, kAll);
    const CpuSlotDesc v2_B = make_slot(rng, 64, in_dim, out_v, 0.25f, kAnswer);

    std::vector<float> yq_init(static_cast<size_t>(M) * static_cast<size_t>(out_q));
    std::vector<float> yk_init(static_cast<size_t>(M) * static_cast<size_t>(out_k));
    std::vector<float> yv_init(static_cast<size_t>(M) * static_cast<size_t>(out_v));
    for (float& v : yq_init) v = det_rand(rng, 0.4f);
    for (float& v : yk_init) v = det_rand(rng, 0.4f);
    for (float& v : yv_init) v = det_rand(rng, 0.4f);

    const size_t tmp_cap = hf::nemochonk::lora_qkv_2stage_tmp_floats(3, 3, M, max_rank);

    // Run Slot-2 = A, then swap to B, then swap to nullptr (same buffer & call site).
    for (int step = 0; step < 3; ++step) {
        const CpuSlotDesc* q2 = (step == 0) ? &q2_A : ((step == 1) ? &q2_B : nullptr);
        const CpuSlotDesc* v2 = (step == 0) ? &v2_A : ((step == 1) ? &v2_B : nullptr);

        std::vector<float> yq = yq_init, yk = yk_init, yv = yv_init;
        std::vector<double> rq(yq_init.begin(), yq_init.end());
        std::vector<double> rv(yv_init.begin(), yv_init.end());
        std::vector<float> d_tmp(tmp_cap, qnan);

        std::array<TargetDesc, 3> tgts = {{
            {0, {&q0, &q1, q2}, yq.data(), out_q, 0},
            {-1, {nullptr, nullptr, nullptr}, yk.data(), out_k, 0}, // SKIPPED target k!
            {2, {&v0, &v1, v2}, yv.data(), out_v, 0},
        }};

        const LaunchStats st = dispatch_mirror_qkv_2stage(
            tgts, 3, x.data(), M, in_dim, d_tmp.data(), max_rank, tmp_cap, flags.data());
        check(st.stage1_ctas == 128 && st.stage2_ctas == 68, "partial skip Q+V -> S1=128, S2=68");
        check_tmp_no_stale_nans(
            d_tmp, {true, false, true}, 3, M, max_rank,
            "partial Q+V active d_tmp zero stale NaNs",
            "partial K skipped d_tmp plane untouched");

        bool k_untouched = true;
        for (size_t i = 0; i < yk.size(); ++i) {
            if (!bits_equal_f32(yk[i], yk_init[i])) k_untouched = false;
        }
        check(k_untouched, "skipped target k output bit-exact untouched");

        run_fp64_reference(tgts[0].slots, x.data(), rq.data(), M, in_dim, out_q, 0, flags.data());
        run_fp64_reference(tgts[2].slots, x.data(), rv.data(), M, in_dim, out_v, 0, flags.data());
        check_near(check_target_parity_and_padding(yq, rq, yq_init, M, out_q, 0, "q pad"), 1e-5, "Slot-2 swap q parity");
        check_near(check_target_parity_and_padding(yv, rv, yv_init, M, out_v, 0, "v pad"), 1e-5, "Slot-2 swap v parity");
    }

    // All rows Prompt (0) with ThinkOnly + AnswerOnly -> union_mask == 0 zeroes d_tmp and leaves y untouched!
    {
        const std::vector<uint8_t> prompt_only(static_cast<size_t>(M), 0u);
        const CpuSlotDesc t0 = make_slot(rng, 32, in_dim, out_k, 0.5f, kThink);
        const CpuSlotDesc t1 = make_slot(rng, 32, in_dim, out_k, 0.5f, kAnswer);
        std::vector<float> yk = yk_init;
        std::vector<float> d_tmp(tmp_cap, qnan);
        std::array<TargetDesc, 3> tgts = {{
            {-1, {nullptr, nullptr, nullptr}, nullptr, 0, 0},
            {1, {&t0, &t1, nullptr}, yk.data(), out_k, 0},
            {-1, {nullptr, nullptr, nullptr}, nullptr, 0, 0},
        }};
        dispatch_mirror_qkv_2stage(tgts, 3, x.data(), M, in_dim, d_tmp.data(), max_rank, tmp_cap, prompt_only.data());
        check_tmp_no_stale_nans(
            d_tmp, {false, true, false}, 3, M, max_rank,
            "all-gated active target d_tmp zeroed (no NaNs)",
            "all-gated inactive targets untouched");
        bool exact = true;
        for (size_t i = 0; i < yk.size(); ++i) {
            if (!bits_equal_f32(yk[i], yk_init[i])) exact = false;
        }
        check(exact, "all-gated rows leave y bit-exact untouched");
    }

    // Undersized tmp_capacity_floats triggers clean fallback matching sequential ref.
    {
        const CpuSlotDesc f0 = make_slot(rng, 16, in_dim, out_k, 0.3f, kAll);
        std::vector<float> yk = yk_init;
        std::vector<double> rk(yk_init.begin(), yk_init.end());
        std::vector<float> d_tmp(16, qnan);
        std::array<TargetDesc, 3> tgts = {{
            {-1, {nullptr, nullptr, nullptr}, nullptr, 0, 0},
            {1, {&f0, nullptr, nullptr}, yk.data(), out_k, 0},
            {-1, {nullptr, nullptr, nullptr}, nullptr, 0, 0},
        }};
        const LaunchStats st = dispatch_mirror_qkv_2stage(
            tgts, 3, x.data(), M, in_dim, d_tmp.data(), max_rank, /*tmp_capacity_floats=*/16u, nullptr);
        check(st.used_fallback, "undersized tmp_capacity_floats triggers fallback");
        run_fp64_reference(tgts[1].slots, x.data(), rk.data(), M, in_dim, out_k, 0, nullptr);
        check_near(check_target_parity_and_padding(yk, rk, yk_init, M, out_k, 0, "fb pad"), 1e-5, "undersized fallback parity");
    }

    // Early stop == 1 leaves y bit-exact untouched.
    {
        std::vector<float> yq = yq_init;
        std::vector<float> d_tmp(tmp_cap, qnan);
        std::array<TargetDesc, 3> tgts = {{
            {0, {&q0, &q1, &q2_A}, yq.data(), out_q, 0},
            {-1, {nullptr, nullptr, nullptr}, nullptr, 0, 0},
            {-1, {nullptr, nullptr, nullptr}, nullptr, 0, 0},
        }};
        dispatch_mirror_qkv_2stage(tgts, 3, x.data(), M, in_dim, d_tmp.data(), max_rank, tmp_cap, flags.data(), /*early_stop=*/1);
        bool exact = true;
        for (size_t i = 0; i < yq.size(); ++i) {
            if (!bits_equal_f32(yq[i], yq_init[i])) exact = false;
        }
        check(exact, "d_early_stop=1 leaves y bit-exact untouched");
    }

    // Stage-1 vec4 vs scalar equivalence.
    {
        const CpuSlotDesc s0 = make_slot(rng, 64, in_dim, out_k, 0.3f, kAll);
        const CpuSlotDesc s1 = make_slot(rng, 32, in_dim, out_k, 0.2f, kAll);
        const CpuSlotDesc s2 = make_slot(rng, 13, in_dim, out_k, 0.4f, kAll);
        std::vector<float> y_vec = yk_init, y_sca = yk_init;
        std::vector<float> t_vec(tmp_cap, qnan), t_sca(tmp_cap, qnan);
        std::array<TargetDesc, 3> tv = {{{-1, {}, nullptr, 0, 0}, {1, {&s0, &s1, &s2}, y_vec.data(), out_k, 0}, {-1, {}, nullptr, 0, 0}}};
        std::array<TargetDesc, 3> ts = {{{-1, {}, nullptr, 0, 0}, {1, {&s0, &s1, &s2}, y_sca.data(), out_k, 0}, {-1, {}, nullptr, 0, 0}}};
        dispatch_mirror_qkv_2stage(tv, 3, x.data(), M, in_dim, t_vec.data(), max_rank, tmp_cap, nullptr, 0, false);
        dispatch_mirror_qkv_2stage(ts, 3, x.data(), M, in_dim, t_sca.data(), max_rank, tmp_cap, nullptr, 0, true);
        double max_diff = 0.0;
        for (size_t i = 0; i < y_vec.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(y_vec[i]) - static_cast<double>(y_sca[i])));
        }
        std::printf("  Stage-1 vec4 vs scalar max_abs_diff = %.3e\n", max_diff);
        check_near(max_diff, 1e-6, "Stage-1 vec4 vs scalar equivalence");
    }
}

} // namespace

int main() {
    std::printf("=== Block-1C (W3A-1) 2-Stage Horizontal QKV + 3-Slot LoRA CPU Test ===\n");
    test_env_parsing_and_gating();
    test_tmp_layout_bijectivity_and_geometry();
    test_qkv_matrix_shapes_and_ms();
    test_phase_gates_partial_targets_and_slot2_swap();
    std::printf("PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
