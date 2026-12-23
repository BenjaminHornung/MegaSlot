// Standalone CPU reference, parity, gating & launch-count test for Block-1B
// Single-Launch Fused A+B + Horizontal {wq, wk, wv} RDNA3 LoRA.
//
// Compile & run (no GPU required):
//   mkdir -p /tmp/megaslot_b1b_test
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I nefon/include -I nefon/third_party
//       nefon/tests/test_lora_singlepass_cpu.cpp
//       -o /tmp/megaslot_b1b_test/test_lora_singlepass_cpu
//   /tmp/megaslot_b1b_test/test_lora_singlepass_cpu
//
// ASan/UBSan:
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined
//       -fno-omit-frame-pointer -I nefon/include -I nefon/third_party
//       nefon/tests/test_lora_singlepass_cpu.cpp
//       -o /tmp/megaslot_b1b_test/test_lora_singlepass_cpu_asan
//   /tmp/megaslot_b1b_test/test_lora_singlepass_cpu_asan

#define NEFON_RUNTIME_LORA_CPU_ONLY 1
#include "nemochonk_lora_singlepass.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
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
    std::vector<float> a_f32;       // bf16-decoded for FP64 reference
    std::vector<float> b_f32;       // bf16-decoded [out_dim, rank] for FP64 reference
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
    float amp_a = 0.08f,
    float amp_b = 0.08f)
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

// Exact FP64 reference over the BF16-decoded weights stored in each active slot.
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

// Exact CPU mirror of lora_singlepass_cta_body<NumSlots, MaxM>:
//   - Block size 256 (8 Wave32 warps), BT = 1024 (4 cols/thread) or 256 (1 col/thread).
//   - Stage 1: 1 warp per rank row r = warp_id + 8*k, vectorized float4/uint2 path when
//     in_dim % 4 == 0 else scalar path, strictly width-32 shfl_down (16, 8, 4, 2, 1),
//     writing sh_h[s][ml][r] into LDS (poisoned initially with NaN to catch any bad read).
//   - Stage 2: c outer, slot loop, unroll-4 r loop over B_T[r, o], 1x y[m, o] += acc[ml].
template <int NumSlots, int MaxM>
int mirror_singlepass_target_exec(
    const std::array<const CpuSlotDesc*, NumSlots>& slots,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    int y_stride,
    const uint8_t* flags,
    int32_t early_stop,
    bool force_scalar_stage1 = false,
    size_t* out_lds_bytes = nullptr)
{
    if (out_lds_bytes) {
        *out_lds_bytes = hf::nemochonk::lora_single_pass_lds_bytes(
            NumSlots, MaxM, hf::nemochonk::kLoraSinglePassMaxRank);
    }
    const int blocks = hf::nemochonk::lora_single_pass_grid_blocks(out_dim);
    const int bt = hf::nemochonk::lora_single_pass_block_tile(out_dim);
    const int cols_per_thread = bt / hf::nemochonk::kLoraSinglePassThreads;
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;

    for (int bx = 0; bx < blocks; ++bx) {
        if (early_stop != 0) continue;

        const int m_cnt = std::min(MaxM, M);
        std::array<uint32_t, NumSlots> active_mask{};
        uint32_t union_mask = 0u;
        int max_r = 0;
        for (int s = 0; s < NumSlots; ++s) {
            const CpuSlotDesc* d = slots[static_cast<size_t>(s)];
            if (!d || !d->present || d->rank <= 0 ||
                d->rank > hf::nemochonk::kLoraSinglePassMaxRank ||
                d->scale == 0.0f ||
                (d->in_dim > 0 && d->in_dim != in_dim) ||
                (d->out_dim > 0 && d->out_dim != out_dim)) {
                continue;
            }
            uint32_t mk = 0u;
            for (int ml = 0; ml < m_cnt; ++ml) {
                if (phase_row_active(d->phase_gate, flags, ml)) {
                    mk |= (1u << ml);
                }
            }
            if (mk != 0u) {
                active_mask[static_cast<size_t>(s)] = mk;
                union_mask |= mk;
                max_r = std::max(max_r, d->rank);
            }
        }
        if (union_mask == 0u || max_r <= 0) {
            continue;
        }

        // Poison LDS with NaN so reading any uninitialized slot/row fails immediately.
        constexpr int kMaxR = hf::nemochonk::kLoraSinglePassMaxRank;
        std::vector<float> sh_h(
            static_cast<size_t>(NumSlots) * static_cast<size_t>(MaxM) * static_cast<size_t>(kMaxR),
            std::numeric_limits<float>::quiet_NaN());
        auto sh_at = [&](int s, int ml, int r) -> float& {
            return sh_h[(static_cast<size_t>(s) * static_cast<size_t>(MaxM) + static_cast<size_t>(ml)) *
                        static_cast<size_t>(kMaxR) + static_cast<size_t>(r)];
        };

        const bool vec4_ok = !force_scalar_stage1 && ((in_dim & 3) == 0);
        constexpr int kNumWarps = hf::nemochonk::kLoraSinglePassNumWarps;
        constexpr int kWarp = 32;

        // Stage 1: 1 Wave32 warp per rank row r = warp_id + 8*k
        for (int warp_id = 0; warp_id < kNumWarps; ++warp_id) {
            for (int r = warp_id; r < max_r; r += kNumWarps) {
                std::array<std::array<std::array<float, kWarp>, MaxM>, NumSlots> lane_acc{};
                for (int lane = 0; lane < kWarp; ++lane) {
                    if (vec4_ok) {
                        const int n4 = in_dim >> 2;
                        for (int i4 = lane; i4 < n4; i4 += kWarp) {
                            for (int s = 0; s < NumSlots; ++s) {
                                const uint32_t mk = active_mask[static_cast<size_t>(s)];
                                if (mk == 0u) continue;
                                const CpuSlotDesc* d = slots[static_cast<size_t>(s)];
                                if (r >= d->rank) continue;
                                const size_t base_a = static_cast<size_t>(r) * static_cast<size_t>(in_dim) +
                                                      static_cast<size_t>(i4 * 4);
                                const float a0 = bf16_bits_to_f32(d->a_bf16[base_a]);
                                const float a1 = bf16_bits_to_f32(d->a_bf16[base_a + 1]);
                                const float a2 = bf16_bits_to_f32(d->a_bf16[base_a + 2]);
                                const float a3 = bf16_bits_to_f32(d->a_bf16[base_a + 3]);
                                for (int ml = 0; ml < MaxM; ++ml) {
                                    if ((mk & (1u << ml)) == 0u) continue;
                                    const size_t base_x = static_cast<size_t>(ml) * static_cast<size_t>(in_dim) +
                                                          static_cast<size_t>(i4 * 4);
                                    float acc = lane_acc[static_cast<size_t>(s)][static_cast<size_t>(ml)][static_cast<size_t>(lane)];
                                    acc += a0 * x[base_x];
                                    acc += a1 * x[base_x + 1];
                                    acc += a2 * x[base_x + 2];
                                    acc += a3 * x[base_x + 3];
                                    lane_acc[static_cast<size_t>(s)][static_cast<size_t>(ml)][static_cast<size_t>(lane)] = acc;
                                }
                            }
                        }
                    } else {
                        for (int i = lane; i < in_dim; i += kWarp) {
                            for (int s = 0; s < NumSlots; ++s) {
                                const uint32_t mk = active_mask[static_cast<size_t>(s)];
                                if (mk == 0u) continue;
                                const CpuSlotDesc* d = slots[static_cast<size_t>(s)];
                                if (r >= d->rank) continue;
                                const float av = bf16_bits_to_f32(
                                    d->a_bf16[static_cast<size_t>(r) * static_cast<size_t>(in_dim) + static_cast<size_t>(i)]);
                                for (int ml = 0; ml < MaxM; ++ml) {
                                    if ((mk & (1u << ml)) == 0u) continue;
                                    const float xv = x[static_cast<size_t>(ml) * static_cast<size_t>(in_dim) + static_cast<size_t>(i)];
                                    lane_acc[static_cast<size_t>(s)][static_cast<size_t>(ml)][static_cast<size_t>(lane)] += av * xv;
                                }
                            }
                        }
                    }
                }

                // Exact width-32 shfl_down reduction tree (off = 16, 8, 4, 2, 1)
                for (int s = 0; s < NumSlots; ++s) {
                    const uint32_t mk = active_mask[static_cast<size_t>(s)];
                    if (mk == 0u) continue;
                    const CpuSlotDesc* d = slots[static_cast<size_t>(s)];
                    if (r >= d->rank) continue;
                    for (int ml = 0; ml < MaxM; ++ml) {
                        if ((mk & (1u << ml)) == 0u) continue;
                        std::array<float, kWarp> reg = lane_acc[static_cast<size_t>(s)][static_cast<size_t>(ml)];
                        for (int off = 16; off > 0; off >>= 1) {
                            for (int lane = 0; lane + off < kWarp; ++lane) {
                                reg[static_cast<size_t>(lane)] += reg[static_cast<size_t>(lane + off)];
                            }
                        }
                        sh_at(s, ml, r) = d->scale * reg[0];
                    }
                }
            }
        }

        // Single CTA-uniform __syncthreads() happens here.

        // Stage 2: c outer, slot loop, unroll-4 r loop over B_T[r, o], 1x y[m, o] += acc[ml]
        const int base_o = bx * bt;
        for (int tid = 0; tid < hf::nemochonk::kLoraSinglePassThreads; ++tid) {
            for (int c = 0; c < cols_per_thread; ++c) {
                const int o = base_o + c * hf::nemochonk::kLoraSinglePassThreads + tid;
                if (o >= out_dim) break;

                std::array<float, MaxM> acc{};
                for (int s = 0; s < NumSlots; ++s) {
                    const uint32_t mk = active_mask[static_cast<size_t>(s)];
                    if (mk == 0u) continue;
                    const CpuSlotDesc* d = slots[static_cast<size_t>(s)];
                    const int rank = d->rank;
                    int r = 0;
                    for (; r + 3 < rank; r += 4) {
                        const float b0 = bf16_bits_to_f32(
                            d->b_t_bf16[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)]);
                        const float b1 = bf16_bits_to_f32(
                            d->b_t_bf16[static_cast<size_t>(r + 1) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)]);
                        const float b2 = bf16_bits_to_f32(
                            d->b_t_bf16[static_cast<size_t>(r + 2) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)]);
                        const float b3 = bf16_bits_to_f32(
                            d->b_t_bf16[static_cast<size_t>(r + 3) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)]);
                        for (int ml = 0; ml < MaxM; ++ml) {
                            if ((mk & (1u << ml)) != 0u) {
                                acc[static_cast<size_t>(ml)] +=
                                    b0 * sh_at(s, ml, r) +
                                    b1 * sh_at(s, ml, r + 1) +
                                    b2 * sh_at(s, ml, r + 2) +
                                    b3 * sh_at(s, ml, r + 3);
                            }
                        }
                    }
                    for (; r < rank; ++r) {
                        const float bv = bf16_bits_to_f32(
                            d->b_t_bf16[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)]);
                        for (int ml = 0; ml < MaxM; ++ml) {
                            if ((mk & (1u << ml)) != 0u) {
                                acc[static_cast<size_t>(ml)] += bv * sh_at(s, ml, r);
                            }
                        }
                    }
                }

                for (int ml = 0; ml < MaxM; ++ml) {
                    if ((union_mask & (1u << ml)) != 0u) {
                        y[static_cast<size_t>(ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] +=
                            acc[static_cast<size_t>(ml)];
                    }
                }
            }
        }
    }
    return blocks;
}

template <int NumSlots>
int dispatch_mirror_singlepass(
    const std::array<const CpuSlotDesc*, NumSlots>& slots,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    int y_stride,
    const uint8_t* flags,
    int32_t early_stop = 0,
    bool force_scalar_stage1 = false,
    size_t* out_lds_bytes = nullptr)
{
    if (M == 1) {
        return mirror_singlepass_target_exec<NumSlots, 1>(
            slots, x, y, M, in_dim, out_dim, y_stride, flags, early_stop, force_scalar_stage1, out_lds_bytes);
    }
    if (M <= 8) {
        return mirror_singlepass_target_exec<NumSlots, 8>(
            slots, x, y, M, in_dim, out_dim, y_stride, flags, early_stop, force_scalar_stage1, out_lds_bytes);
    }
    return mirror_singlepass_target_exec<NumSlots, hf::nemochonk::kLoraSinglePassMaxM>(
        slots, x, y, M, in_dim, out_dim, y_stride, flags, early_stop, force_scalar_stage1, out_lds_bytes);
}

// Mirror of the horizontal {wq, wk, wv} single-pass kernel: one grid spanning
// blocks_q + blocks_k + blocks_v sharing x, computing only target t's h_t per CTA.
int dispatch_mirror_qkv_3slot(
    const std::array<const CpuSlotDesc*, 3>& slots_q, float* y_q, int out_q, int stride_q,
    const std::array<const CpuSlotDesc*, 3>& slots_k, float* y_k, int out_k, int stride_k,
    const std::array<const CpuSlotDesc*, 3>& slots_v, float* y_v, int out_v, int stride_v,
    const float* x, int M, int in_dim, const uint8_t* flags, int32_t early_stop = 0)
{
    const int bq = dispatch_mirror_singlepass<3>(slots_q, x, y_q, M, in_dim, out_q, stride_q, flags, early_stop);
    const int bk = dispatch_mirror_singlepass<3>(slots_k, x, y_k, M, in_dim, out_k, stride_k, flags, early_stop);
    const int bv = dispatch_mirror_singlepass<3>(slots_v, x, y_v, M, in_dim, out_v, stride_v, flags, early_stop);
    return bq + bk + bv;
}

double compute_max_abs_err_and_check_padding(
    const std::vector<float>& y_got,
    const std::vector<double>& y_ref,
    const std::vector<float>& y_init,
    int M,
    int out_dim,
    int y_stride,
    const char* label)
{
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    double max_err = 0.0;
    bool pad_ok = true;
    for (int m = 0; m < M; ++m) {
        for (int o = 0; o < out_dim; ++o) {
            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o);
            const double err = std::fabs(static_cast<double>(y_got[idx]) - y_ref[idx]);
            if (err > max_err) max_err = err;
        }
        for (int o = out_dim; o < eff_stride; ++o) {
            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o);
            if (!bits_equal_f32(y_got[idx], y_init[idx])) {
                pad_ok = false;
            }
        }
    }
    check(pad_ok, label);
    return max_err;
}

void test_env_parsing_and_gating() {
    hf::env::unset("NEFON_LORA_SINGLE_PASS");
    check(hf::nemochonk::parse_lora_single_pass_env() == false, "env unset defaults to false (opt-in)");

    hf::env::set("NEFON_LORA_SINGLE_PASS", "0");
    check(hf::nemochonk::parse_lora_single_pass_env() == false, "env NEFON=0 -> false");

    hf::env::set("NEFON_LORA_SINGLE_PASS", "false");
    check(hf::nemochonk::parse_lora_single_pass_env() == false, "env NEFON=false -> false");

    hf::env::set("NEFON_LORA_SINGLE_PASS", "OFF");
    check(hf::nemochonk::parse_lora_single_pass_env() == false, "env NEFON=OFF -> false");

    hf::env::set("NEFON_LORA_SINGLE_PASS", "No");
    check(hf::nemochonk::parse_lora_single_pass_env() == false, "env NEFON=No -> false");

    hf::env::set("NEFON_LORA_SINGLE_PASS", "1");
    check(hf::nemochonk::parse_lora_single_pass_env() == true, "env NEFON=1 -> true");

    // Verify MEGASLOT_* takes precedence over NEFON_*.
#if defined(_WIN32)
    _putenv_s("NEFON_LORA_SINGLE_PASS", "1");
    _putenv_s("MEGASLOT_LORA_SINGLE_PASS", "0");
#else
    setenv("NEFON_LORA_SINGLE_PASS", "1", 1);
    setenv("MEGASLOT_LORA_SINGLE_PASS", "0", 1);
#endif
    check(hf::nemochonk::parse_lora_single_pass_env() == false, "MEGASLOT=0 overrides NEFON=1");

#if defined(_WIN32)
    _putenv_s("NEFON_LORA_SINGLE_PASS", "0");
    _putenv_s("MEGASLOT_LORA_SINGLE_PASS", "1");
#else
    setenv("NEFON_LORA_SINGLE_PASS", "0", 1);
    setenv("MEGASLOT_LORA_SINGLE_PASS", "1", 1);
#endif
    check(hf::nemochonk::parse_lora_single_pass_env() == true, "MEGASLOT=1 overrides NEFON=0");
    hf::env::unset("NEFON_LORA_SINGLE_PASS");

    // Fallback gating assertions.
    check(hf::nemochonk::lora_single_pass_can_use(1, 0, true, true), "can_use M=1 r=0");
    check(hf::nemochonk::lora_single_pass_can_use(7, 64, true, true), "can_use M=7 r=64");
    check(hf::nemochonk::lora_single_pass_can_use(11, 64, true, true), "can_use M=11 r=64");
    check(!hf::nemochonk::lora_single_pass_can_use(0, 64, true, true), "reject M=0");
    check(!hf::nemochonk::lora_single_pass_can_use(12, 64, true, true), "fallback M=12");
    check(!hf::nemochonk::lora_single_pass_can_use(7, 96, true, true), "fallback r=96");
    check(!hf::nemochonk::lora_single_pass_can_use(7, 65, true, true), "fallback r=65");
    check(!hf::nemochonk::lora_single_pass_can_use(7, -1, true, true), "reject r<0");
    check(!hf::nemochonk::lora_single_pass_can_use(7, 64, false, true), "fallback !coalesced_mtiled");
    check(!hf::nemochonk::lora_single_pass_can_use(7, 64, true, false), "fallback env=0");
}

void test_launch_counts_and_lds_budget() {
    using namespace hf::nemochonk;

    // Core v6 exact topology: 152 targets, 8 {wq, wk, wv} groups.
    const auto c1 = compute_lora_launch_counts(152, 8, 1);
    check(c1.baseline_2stage_nodes == 304, "1-slot baseline == 304");
    check(c1.p2b_vertical_3slot_nodes == 304, "1-slot P2-B == 304");
    check(c1.singlepass_per_target_nodes == 152, "1-slot single-pass == 152");
    check(c1.horizontal_singlepass_nodes == 136, "1-slot horizontal single-pass == 136");

    const auto c3 = compute_lora_launch_counts(152, 8, 3);
    check(c3.baseline_2stage_nodes == 912, "3-slot baseline == 912");
    check(c3.p2b_vertical_3slot_nodes == 304, "3-slot P2-B == 304");
    check(c3.singlepass_per_target_nodes == 152, "3-slot single-pass == 152");
    check(c3.horizontal_singlepass_nodes == 136, "3-slot horizontal single-pass == 136");

    const auto c0 = compute_lora_launch_counts(152, 8, 0);
    check(c0.baseline_2stage_nodes == 0 && c0.horizontal_singlepass_nodes == 0, "0-slot == 0 nodes");

    // Grid tile & CTA counts for exact Core v6 dims.
    check(lora_single_pass_block_tile(256) == 256, "BT(256) == 256");
    check(lora_single_pass_block_tile(768) == 256, "BT(768) == 256");
    check(lora_single_pass_block_tile(1024) == 1024, "BT(1024) == 1024");
    check(lora_single_pass_block_tile(3072) == 1024, "BT(3072) == 1024");
    check(lora_single_pass_block_tile(4096) == 1024, "BT(4096) == 1024");
    check(lora_single_pass_block_tile(12288) == 1024, "BT(12288) == 1024");

    check(lora_single_pass_grid_blocks(256) == 1, "blocks(256) == 1");
    check(lora_single_pass_grid_blocks(768) == 3, "blocks(768) == 3");
    check(lora_single_pass_grid_blocks(3072) == 3, "blocks(3072) == 3");
    check(lora_single_pass_grid_blocks(4096) == 4, "blocks(4096) == 4");
    check(lora_single_pass_grid_blocks(12288) == 12, "blocks(12288) == 12");
    check(lora_single_pass_grid_blocks(4096) + lora_single_pass_grid_blocks(256) +
              lora_single_pass_grid_blocks(256) == 6,
          "QKV(4096,256,256) == 6 CTAs");

    // LDS proofs (<< 64 KiB).
    check(lora_single_pass_lds_bytes(1, 11, 64) == 2816u, "1-slot M=11 r=64 LDS == 2816 B");
    check(lora_single_pass_lds_bytes(3, 11, 64) == 8448u, "3-slot M=11 r=64 LDS == 8448 B");
    check(lora_single_pass_lds_bytes(3, 8, 64) == 6144u, "3-slot M=8 r=64 LDS == 6144 B");
    check(lora_single_pass_lds_bytes(3, 1, 64) == 768u, "3-slot M=1 r=64 LDS == 768 B");
    check(lora_single_pass_lds_bytes(3, 11, 64) < 65536u, "3-slot LDS << 64 KiB");
}

void test_single_target_parity_matrix() {
    uint64_t rng = 0xB1B51A7E20261223ULL;
    const std::array<int, 6> kMs = {1, 2, 4, 7, 8, 11};
    const std::array<int, 4> kRanks = {0, 16, 32, 64};

    // Test both BT=1024 (out_dim=1152, partial tail block!) and BT=256 (out_dim=260, partial tail!).
    const std::array<std::pair<int, int>, 2> kShapes = {{{128, 1152}, {131, 260}}};

    double worst_err = 0.0;
    for (const auto& [in_dim, out_dim] : kShapes) {
        for (int M : kMs) {
            const int y_stride = out_dim + 19; // non-zero padding guard
            std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(in_dim));
            for (float& v : x) v = det_rand(rng, 1.0f);

            std::vector<float> y_init(static_cast<size_t>(M) * static_cast<size_t>(y_stride));
            for (float& v : y_init) v = det_rand(rng, 0.5f);

            for (int rank : kRanks) {
                // 1 active slot (direct), 2 active slots (s0 + s2), 3 active slots (s0 + s1 + s2)
                for (int n_active : {1, 2, 3}) {
                    const CpuSlotDesc s0 = make_slot(rng, rank, in_dim, out_dim, 0.35f, 0u);
                    const CpuSlotDesc s1 = make_slot(rng, (n_active >= 2 && rank > 0) ? std::max(1, rank / 2) : rank,
                                                     in_dim, out_dim, 0.25f, 0u);
                    const CpuSlotDesc s2 = make_slot(rng, rank, in_dim, out_dim, 0.30f, 0u);

                    std::array<const CpuSlotDesc*, 3> slots = {
                        &s0,
                        (n_active >= 3) ? &s1 : nullptr,
                        (n_active >= 2) ? &s2 : nullptr,
                    };

                    std::vector<float> y_got = y_init;
                    std::vector<double> y_ref(y_init.begin(), y_init.end());

                    run_fp64_reference(slots, x.data(), y_ref.data(), M, in_dim, out_dim, y_stride, nullptr, 0);
                    size_t lds = 0;
                    if (n_active == 1) {
                        std::array<const CpuSlotDesc*, 1> s1_only = {&s0};
                        dispatch_mirror_singlepass<1>(
                            s1_only, x.data(), y_got.data(), M, in_dim, out_dim, y_stride, nullptr, 0, false, &lds);
                        check(lds <= 2816u, "1-slot LDS <= 2816 B");
                    } else {
                        dispatch_mirror_singlepass<3>(
                            slots, x.data(), y_got.data(), M, in_dim, out_dim, y_stride, nullptr, 0, false, &lds);
                        check(lds <= 8448u, "3-slot LDS <= 8448 B");
                    }

                    if (rank == 0) {
                        bool exact = true;
                        for (size_t i = 0; i < y_got.size(); ++i) {
                            if (!bits_equal_f32(y_got[i], y_init[i])) exact = false;
                        }
                        check(exact, "rank==0 leaves y bit-exact untouched");
                    } else {
                        const double err = compute_max_abs_err_and_check_padding(
                            y_got, y_ref, y_init, M, out_dim, y_stride, "single-target padding untouched");
                        if (err > worst_err) worst_err = err;
                        check_near(err, 1e-5, "single-target FP64 parity");
                    }
                }
            }
        }
    }
    std::printf("  single-target parity worst max_abs_err = %.3e\n", worst_err);
}

void test_odd_ranks_and_cpu_ref_agreement() {
    uint64_t rng = 0x51A7F00D12345678ULL;
    const int M = 7;
    const int in_dim = 64;
    const int out_dim = 259; // non-multiple of 256
    const int y_stride = out_dim + 7;

    std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(in_dim));
    for (float& v : x) v = det_rand(rng, 0.9f);
    std::vector<float> y_init(static_cast<size_t>(M) * static_cast<size_t>(y_stride));
    for (float& v : y_init) v = det_rand(rng, 0.4f);

    for (int r : {1, 7, 17, 63}) {
        const CpuSlotDesc s0 = make_slot(rng, r, in_dim, out_dim, 0.4f, 0u);
        const CpuSlotDesc s1 = make_slot(rng, 3, in_dim, out_dim, 0.2f, 0u);
        const CpuSlotDesc s2 = make_slot(rng, r, in_dim, out_dim, 0.3f, 0u);
        std::array<const CpuSlotDesc*, 3> slots = {&s0, &s1, &s2};

        std::vector<float> y_got = y_init;
        std::vector<float> y_cpu_ref = y_init;
        std::vector<double> y_fp64(y_init.begin(), y_init.end());

        dispatch_mirror_singlepass<3>(slots, x.data(), y_got.data(), M, in_dim, out_dim, y_stride, nullptr);
        run_fp64_reference(slots, x.data(), y_fp64.data(), M, in_dim, out_dim, y_stride, nullptr);

        hf::nemochonk::LoRACpuRefMatrix m0{s0.a_f32.data(), s0.b_f32.data(), s0.scale, s0.rank, in_dim, out_dim};
        hf::nemochonk::LoRACpuRefMatrix m1{s1.a_f32.data(), s1.b_f32.data(), s1.scale, s1.rank, in_dim, out_dim};
        hf::nemochonk::LoRACpuRefMatrix m2{s2.a_f32.data(), s2.b_f32.data(), s2.scale, s2.rank, in_dim, out_dim};
        hf::nemochonk::apply_3slot_lora_cpu_ref(&m0, 1.0f, &m1, &m2, x.data(), y_cpu_ref.data(), M, y_stride);

        const double err64 = compute_max_abs_err_and_check_padding(
            y_got, y_fp64, y_init, M, out_dim, y_stride, "odd-rank padding untouched");
        check_near(err64, 1e-5, "odd-rank FP64 parity");

        double err_ref = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int o = 0; o < out_dim; ++o) {
                const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(y_stride) + static_cast<size_t>(o);
                err_ref = std::max(err_ref, std::fabs(static_cast<double>(y_got[idx] - y_cpu_ref[idx])));
            }
        }
        check_near(err_ref, 1e-5, "odd-rank apply_3slot_lora_cpu_ref parity");
    }
}

void test_phase_gates_and_early_stop() {
    uint64_t rng = 0xCAFEBABE99887766ULL;
    const int M = 11;
    const int in_dim = 64;
    const int out_dim = 256;
    const int y_stride = out_dim + 12;

    std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(in_dim));
    for (float& v : x) v = det_rand(rng, 1.0f);
    std::vector<float> y_init(static_cast<size_t>(M) * static_cast<size_t>(y_stride));
    for (float& v : y_init) v = det_rand(rng, 0.3f);

    // Mix of Prompt (0), Think (1), Answer (2).
    const std::vector<uint8_t> flags = {0, 1, 1, 2, 0, 2, 1, 0, 2, 1, 2};

    const uint32_t kAll    = static_cast<uint32_t>(hf::nemochonk::LoRAPhaseGate::All);
    const uint32_t kThink  = static_cast<uint32_t>(hf::nemochonk::LoRAPhaseGate::ThinkOnly);
    const uint32_t kAnswer = static_cast<uint32_t>(hf::nemochonk::LoRAPhaseGate::AnswerOnly);

    // Individual gates + mixed 3-slot combination.
    for (uint32_t gate : {kAll, kThink, kAnswer}) {
        const CpuSlotDesc s0 = make_slot(rng, 32, in_dim, out_dim, 0.3f, gate);
        std::array<const CpuSlotDesc*, 3> slots = {&s0, nullptr, nullptr};
        std::vector<float> y_got = y_init;
        std::vector<double> y_ref(y_init.begin(), y_init.end());

        dispatch_mirror_singlepass<3>(slots, x.data(), y_got.data(), M, in_dim, out_dim, y_stride, flags.data());
        run_fp64_reference(slots, x.data(), y_ref.data(), M, in_dim, out_dim, y_stride, flags.data());

        const double err = compute_max_abs_err_and_check_padding(
            y_got, y_ref, y_init, M, out_dim, y_stride, "phase-gate padding untouched");
        check_near(err, 1e-5, "single phase-gate FP64 parity");

        bool gated_exact = true;
        for (int m = 0; m < M; ++m) {
            if (!phase_row_active(gate, flags.data(), m)) {
                for (int o = 0; o < out_dim; ++o) {
                    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(y_stride) + static_cast<size_t>(o);
                    if (!bits_equal_f32(y_got[idx], y_init[idx])) gated_exact = false;
                }
            }
        }
        check(gated_exact, "gated-off rows bit-exact untouched");
    }

    // Mixed: s0=All, s1=ThinkOnly, s2=AnswerOnly
    {
        const CpuSlotDesc s0 = make_slot(rng, 64, in_dim, out_dim, 0.2f, kAll);
        const CpuSlotDesc s1 = make_slot(rng, 32, in_dim, out_dim, 0.3f, kThink);
        const CpuSlotDesc s2 = make_slot(rng, 16, in_dim, out_dim, 0.4f, kAnswer);
        std::array<const CpuSlotDesc*, 3> slots = {&s0, &s1, &s2};

        std::vector<float> y_got = y_init;
        std::vector<double> y_ref(y_init.begin(), y_init.end());
        dispatch_mirror_singlepass<3>(slots, x.data(), y_got.data(), M, in_dim, out_dim, y_stride, flags.data());
        run_fp64_reference(slots, x.data(), y_ref.data(), M, in_dim, out_dim, y_stride, flags.data());
        const double err = compute_max_abs_err_and_check_padding(
            y_got, y_ref, y_init, M, out_dim, y_stride, "mixed-gate padding untouched");
        check_near(err, 1e-5, "mixed 3-slot phase-gate FP64 parity");

        // Early stop == 1 must leave y completely bit-exact untouched.
        std::vector<float> y_stopped = y_init;
        dispatch_mirror_singlepass<3>(slots, x.data(), y_stopped.data(), M, in_dim, out_dim, y_stride, flags.data(), 1);
        bool stop_exact = true;
        for (size_t i = 0; i < y_stopped.size(); ++i) {
            if (!bits_equal_f32(y_stopped[i], y_init[i])) stop_exact = false;
        }
        check(stop_exact, "d_early_stop=1 leaves y bit-exact untouched");
    }

    // All rows Prompt (0) with ThinkOnly + AnswerOnly -> union_mask == 0, bit-exact untouched.
    {
        const std::vector<uint8_t> prompt_only(static_cast<size_t>(M), 0u);
        const CpuSlotDesc s0 = make_slot(rng, 64, in_dim, out_dim, 0.5f, kThink);
        const CpuSlotDesc s1 = make_slot(rng, 64, in_dim, out_dim, 0.5f, kAnswer);
        std::array<const CpuSlotDesc*, 3> slots = {&s0, &s1, nullptr};
        std::vector<float> y_got = y_init;
        dispatch_mirror_singlepass<3>(slots, x.data(), y_got.data(), M, in_dim, out_dim, y_stride, prompt_only.data());
        bool exact = true;
        for (size_t i = 0; i < y_got.size(); ++i) {
            if (!bits_equal_f32(y_got[i], y_init[i])) exact = false;
        }
        check(exact, "all rows gated off leaves y bit-exact untouched");
    }
}

void test_horizontal_qkv_parity() {
    uint64_t rng = 0xD5A0409602560256ULL;
    const int in_dim = 128; // representative shared x = d_mixed_ (exact QKV dims: 4096, 256, 256)
    const int out_q = 4096;
    const int out_k = 256;
    const int out_v = 256;
    const int gdp_stride = out_q + out_k + out_v; // also verify packed strided GDP-style QKV buffer!

    double worst_q = 0.0, worst_k = 0.0, worst_v = 0.0;

    for (int M : {1, 7, 11}) {
        std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(in_dim));
        for (float& v : x) v = det_rand(rng, 0.8f);

        const uint32_t kAll    = static_cast<uint32_t>(hf::nemochonk::LoRAPhaseGate::All);
        const uint32_t kThink  = static_cast<uint32_t>(hf::nemochonk::LoRAPhaseGate::ThinkOnly);
        const uint32_t kAnswer = static_cast<uint32_t>(hf::nemochonk::LoRAPhaseGate::AnswerOnly);

        std::vector<uint8_t> flags(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) flags[static_cast<size_t>(m)] = static_cast<uint8_t>(m % 3);

        // 3 active slots with mixed ranks & phase gates across {wq, wk, wv}.
        const CpuSlotDesc q0 = make_slot(rng, 64, in_dim, out_q, 0.25f, kAll, 0.05f, 0.05f);
        const CpuSlotDesc q1 = make_slot(rng, 32, in_dim, out_q, 0.20f, kThink, 0.05f, 0.05f);
        const CpuSlotDesc q2 = make_slot(rng, 16, in_dim, out_q, 0.30f, kAnswer, 0.05f, 0.05f);

        const CpuSlotDesc k0 = make_slot(rng, 64, in_dim, out_k, 0.25f, kAll, 0.05f, 0.05f);
        const CpuSlotDesc k1 = make_slot(rng, 0,  in_dim, out_k, 0.00f, kThink); // inactive slot in middle!
        const CpuSlotDesc k2 = make_slot(rng, 32, in_dim, out_k, 0.35f, kAnswer, 0.05f, 0.05f);

        const CpuSlotDesc v0 = make_slot(rng, 16, in_dim, out_v, 0.30f, kThink, 0.05f, 0.05f);
        const CpuSlotDesc v1 = make_slot(rng, 64, in_dim, out_v, 0.20f, kAll, 0.05f, 0.05f);
        const CpuSlotDesc v2 = make_slot(rng, 64, in_dim, out_v, 0.15f, kAnswer, 0.05f, 0.05f);

        const std::array<const CpuSlotDesc*, 3> sq = {&q0, &q1, &q2};
        const std::array<const CpuSlotDesc*, 3> sk = {&k0, &k1, &k2};
        const std::array<const CpuSlotDesc*, 3> sv = {&v0, &v1, &v2};

        // Case A: Distinct DSA buffers (packed).
        std::vector<float> yq_init(static_cast<size_t>(M) * static_cast<size_t>(out_q));
        std::vector<float> yk_init(static_cast<size_t>(M) * static_cast<size_t>(out_k));
        std::vector<float> yv_init(static_cast<size_t>(M) * static_cast<size_t>(out_v));
        for (float& v : yq_init) v = det_rand(rng, 0.5f);
        for (float& v : yk_init) v = det_rand(rng, 0.5f);
        for (float& v : yv_init) v = det_rand(rng, 0.5f);

        std::vector<float> yq = yq_init, yk = yk_init, yv = yv_init;
        std::vector<double> rq(yq_init.begin(), yq_init.end());
        std::vector<double> rk(yk_init.begin(), yk_init.end());
        std::vector<double> rv(yv_init.begin(), yv_init.end());

        const int total_ctas = dispatch_mirror_qkv_3slot(
            sq, yq.data(), out_q, 0,
            sk, yk.data(), out_k, 0,
            sv, yv.data(), out_v, 0,
            x.data(), M, in_dim, flags.data(), 0);
        check(total_ctas == 6, "horizontal QKV(4096,256,256) launches 6 CTAs");

        run_fp64_reference(sq, x.data(), rq.data(), M, in_dim, out_q, 0, flags.data());
        run_fp64_reference(sk, x.data(), rk.data(), M, in_dim, out_k, 0, flags.data());
        run_fp64_reference(sv, x.data(), rv.data(), M, in_dim, out_v, 0, flags.data());

        const double eq = compute_max_abs_err_and_check_padding(yq, rq, yq_init, M, out_q, 0, "DSA wq pad");
        const double ek = compute_max_abs_err_and_check_padding(yk, rk, yk_init, M, out_k, 0, "DSA wk pad");
        const double ev = compute_max_abs_err_and_check_padding(yv, rv, yv_init, M, out_v, 0, "DSA wv pad");
        worst_q = std::max(worst_q, eq);
        worst_k = std::max(worst_k, ek);
        worst_v = std::max(worst_v, ev);
        check_near(eq, 1e-5, "DSA wq(4096) FP64 parity");
        check_near(ek, 1e-5, "DSA wk(256) FP64 parity");
        check_near(ev, 1e-5, "DSA wv(256) FP64 parity");

        // Case B: Packed strided GDP-style d_buf_qkv_ (stride = out_q + out_k + out_v).
        std::vector<float> qkv_init(static_cast<size_t>(M) * static_cast<size_t>(gdp_stride));
        for (float& v : qkv_init) v = det_rand(rng, 0.5f);
        std::vector<float> qkv = qkv_init;
        std::vector<double> qkv_ref(qkv_init.begin(), qkv_init.end());

        dispatch_mirror_qkv_3slot(
            sq, qkv.data(), out_q, gdp_stride,
            sk, qkv.data() + out_q, out_k, gdp_stride,
            sv, qkv.data() + out_q + out_k, out_v, gdp_stride,
            x.data(), M, in_dim, flags.data(), 0);
        run_fp64_reference(sq, x.data(), qkv_ref.data(), M, in_dim, out_q, gdp_stride, flags.data());
        run_fp64_reference(sk, x.data(), qkv_ref.data() + out_q, M, in_dim, out_k, gdp_stride, flags.data());
        run_fp64_reference(sv, x.data(), qkv_ref.data() + out_q + out_k, M, in_dim, out_v, gdp_stride, flags.data());

        double max_qkv_err = 0.0;
        for (size_t i = 0; i < qkv.size(); ++i) {
            max_qkv_err = std::max(max_qkv_err, std::fabs(static_cast<double>(qkv[i]) - qkv_ref[i]));
        }
        check_near(max_qkv_err, 1e-5, "strided packed QKV FP64 parity");
    }

    std::printf("  horizontal QKV(4096,256,256) worst max_abs_err: wq=%.3e wk=%.3e wv=%.3e\n",
                worst_q, worst_k, worst_v);
}

void test_vec4_vs_scalar_stage1_equivalence() {
    uint64_t rng = 0x1234FEDC5678BA90ULL;
    const int M = 8;
    const int in_dim = 128; // divisible by 4
    const int out_dim = 512;
    std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(in_dim));
    for (float& v : x) v = det_rand(rng, 1.0f);
    std::vector<float> y_init(static_cast<size_t>(M) * static_cast<size_t>(out_dim));
    for (float& v : y_init) v = det_rand(rng, 0.2f);

    const CpuSlotDesc s0 = make_slot(rng, 64, in_dim, out_dim, 0.3f, 0u);
    const CpuSlotDesc s1 = make_slot(rng, 32, in_dim, out_dim, 0.2f, 0u);
    const CpuSlotDesc s2 = make_slot(rng, 16, in_dim, out_dim, 0.4f, 0u);
    std::array<const CpuSlotDesc*, 3> slots = {&s0, &s1, &s2};

    std::vector<float> y_vec = y_init, y_sca = y_init;
    dispatch_mirror_singlepass<3>(slots, x.data(), y_vec.data(), M, in_dim, out_dim, 0, nullptr, 0, false);
    dispatch_mirror_singlepass<3>(slots, x.data(), y_sca.data(), M, in_dim, out_dim, 0, nullptr, 0, true);

    std::vector<double> y_fp64(y_init.begin(), y_init.end());
    run_fp64_reference(slots, x.data(), y_fp64.data(), M, in_dim, out_dim, 0, nullptr);
    double max_diff = 0.0;
    double err_vec64 = 0.0;
    double err_sca64 = 0.0;
    int max_ulp_sig = 0;
    for (size_t i = 0; i < y_vec.size(); ++i) {
        const double d = std::fabs(static_cast<double>(y_vec[i]) - static_cast<double>(y_sca[i]));
        if (d > max_diff) max_diff = d;
        err_vec64 = std::max(err_vec64, std::fabs(static_cast<double>(y_vec[i]) - y_fp64[i]));
        err_sca64 = std::max(err_sca64, std::fabs(static_cast<double>(y_sca[i]) - y_fp64[i]));
        const double mag = std::max(std::fabs(static_cast<double>(y_vec[i])),
                                    std::fabs(static_cast<double>(y_sca[i])));
        if (mag >= 0.05 && ((y_vec[i] >= 0.0f) == (y_sca[i] >= 0.0f))) {
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, &y_vec[i], sizeof(ua));
            std::memcpy(&ub, &y_sca[i], sizeof(ub));
            const uint32_t diff_u = (ua > ub) ? (ua - ub) : (ub - ua);
            if (static_cast<int>(diff_u) > max_ulp_sig) max_ulp_sig = static_cast<int>(diff_u);
        }
    }
    std::printf("  Stage-1 vec4 vs scalar: max_abs_diff=%.3e vec_vs_fp64=%.3e sca_vs_fp64=%.3e max_ulp(|y|>=0.05)=%d\n",
                max_diff, err_vec64, err_sca64, max_ulp_sig);
    check_near(err_vec64, 1e-5, "Stage-1 vec4 vs FP64 parity (<1e-5)");
    check_near(err_sca64, 1e-5, "Stage-1 scalar vs FP64 parity (<1e-5)");
    check_near(max_diff, 1e-6, "Stage-1 vec4 vs scalar parity (<1e-6)");
    check(max_ulp_sig <= 16, "Stage-1 vec4 vs scalar within <=16 ULPs (|y|>=0.05)");
}

} // namespace

int main() {
    std::printf("=== Block-1B Single-Pass + Horizontal QKV LoRA CPU Test ===\n");
    test_env_parsing_and_gating();
    test_launch_counts_and_lds_budget();
    test_single_target_parity_matrix();
    test_odd_ranks_and_cpu_ref_agreement();
    test_phase_gates_and_early_stop();
    test_horizontal_qkv_parity();
    test_vec4_vs_scalar_stage1_equivalence();

    std::printf("PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
