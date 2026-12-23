// Standalone CPU reference verification for Block-1 Coalesced M-Tiled Transposed-B LoRA.
// Compile & run without GPU or CMake edits:
//   mkdir -p /tmp/megaslot_b1_test
//   g++ -std=c++20 -O2 -Wall -Wextra -I nefon/include -I nefon/third_party
//       nefon/tests/test_block1_slot0_lora_cpu.cpp nefon/csrc/nemochonk/nemochonk_lora.cpp
//       -lpthread -o /tmp/megaslot_b1_test/test_block1_slot0_lora_cpu
//   /tmp/megaslot_b1_test/test_block1_slot0_lora_cpu

#include "nemochonk_lora.hpp"
#define NEFON_RUNTIME_LORA_CPU_ONLY 1
#include "nemochonk_runtime_lora.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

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

inline bool phase_row_active(uint32_t phase_gate, const uint8_t* flags, int m) noexcept {
    if (phase_gate == 0u || flags == nullptr) return true;
    const uint8_t ph = flags[m];
    return (phase_gate == 1u) ? (ph == 1u) : (ph == 2u);
}

// Deterministic pseudo-random float in [-amp, amp]
inline float det_rand(uint64_t& state, float amp) noexcept {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t u = static_cast<uint32_t>(state >> 40); // 24 bits
    const float t = static_cast<float>(u) / static_cast<float>(1u << 24);
    return (2.0f * t - 1.0f) * amp;
}

// Exact CPU mirror of runtime_lora_stage1_mtiled_shfl_kernel + runtime_lora_stage2_mtiled_bt_kernel
// including:
//   - kStage1ShflThreads=128 (4 sub-warps of width 32), kStage1ShflRTile=2, kStage1ShflMTile=8
//   - Wave32 __shfl_down (off = 16, 8, 4, 2, 1, strictly width=32)
//   - B_T[rank, out_dim] coalesced layout with unroll-by-4, tail, and r >= MaxShRank fallback
//   - active_mask phase gating and y_stride padding guard
void run_block1_kernel_cpu_mirror(
    const uint16_t* a_bf16,
    const uint16_t* b_t_bf16,
    float scale,
    int rank,
    int in_dim,
    int out_dim,
    uint32_t phase_gate,
    const float* x,
    float* y,
    int M,
    int tmp_stride,
    int y_stride,
    const uint8_t* flags,
    std::vector<float>& tmp_buf)
{
    if (rank <= 0 || scale == 0.0f || !a_bf16 || !b_t_bf16) {
        return;
    }

    constexpr int kWarpWidth = 32;
    constexpr int kStage1Threads = 128;
    constexpr int kNumWarps = kStage1Threads / kWarpWidth; // 4
    constexpr int kStage1RTile = 2;
    constexpr int kStage1MTile = 8;
    constexpr int kStage2MTile = 8;

    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    tmp_buf.assign(static_cast<size_t>(M) * static_cast<size_t>(tmp_stride),
                   std::numeric_limits<float>::quiet_NaN());

    // Stage 1 mirror
    const int m_blocks1 = (M + kStage1MTile - 1) / kStage1MTile;
    const int r_blocks1 = (tmp_stride + kStage1RTile - 1) / kStage1RTile;
    for (int bx = 0; bx < m_blocks1; ++bx) {
        const int m0 = bx * kStage1MTile;
        const int m_cnt = std::min(kStage1MTile, M - m0);
        uint32_t active_mask = 0u;
        for (int ml = 0; ml < kStage1MTile; ++ml) {
            if (ml < m_cnt && phase_row_active(phase_gate, flags, m0 + ml)) {
                active_mask |= (1u << ml);
            }
        }
        if (active_mask == 0u) continue;

        for (int by = 0; by < r_blocks1; ++by) {
            const int r0 = by * kStage1RTile;
            if (r0 >= rank) continue;
            const int r_cnt = std::min(kStage1RTile, rank - r0);

            std::array<std::array<std::array<float, kNumWarps>, kStage1RTile>, kStage1MTile> sh_red{};
            // Simulate each of the 4 Wave32 sub-warps independently
            for (int warp_id = 0; warp_id < kNumWarps; ++warp_id) {
                std::array<std::array<float, kWarpWidth>, kStage1MTile> lane_acc0{};
                std::array<std::array<float, kWarpWidth>, kStage1MTile> lane_acc1{};
                for (int lane = 0; lane < kWarpWidth; ++lane) {
                    const int tid = warp_id * kWarpWidth + lane;
                    for (int i = tid; i < in_dim; i += kStage1Threads) {
                        const float av0 = bf16_bits_to_f32(a_bf16[static_cast<size_t>(r0) * in_dim + i]);
                        const float av1 = (r_cnt == 2)
                            ? bf16_bits_to_f32(a_bf16[static_cast<size_t>(r0 + 1) * in_dim + i])
                            : 0.0f;
                        for (int ml = 0; ml < kStage1MTile; ++ml) {
                            if ((active_mask & (1u << ml)) != 0u) {
                                const float xv = x[static_cast<size_t>(m0 + ml) * in_dim + i];
                                lane_acc0[ml][lane] += av0 * xv;
                                if (r_cnt == 2) {
                                    lane_acc1[ml][lane] += av1 * xv;
                                }
                            }
                        }
                    }
                }
                // Wave32 __shfl_down (off = 16, 8, 4, 2, 1, width = 32)
                for (int ml = 0; ml < kStage1MTile; ++ml) {
                    if ((active_mask & (1u << ml)) == 0u) continue;
                    for (int off = 16; off > 0; off >>= 1) {
                        for (int lane = 0; lane < kWarpWidth - off; ++lane) {
                            lane_acc0[ml][lane] += lane_acc0[ml][lane + off];
                        }
                    }
                    sh_red[ml][0][warp_id] = lane_acc0[ml][0];
                    if (r_cnt == 2) {
                        for (int off = 16; off > 0; off >>= 1) {
                            for (int lane = 0; lane < kWarpWidth - off; ++lane) {
                                lane_acc1[ml][lane] += lane_acc1[ml][lane + off];
                            }
                        }
                        sh_red[ml][1][warp_id] = lane_acc1[ml][0];
                    }
                }
            }
            for (int ml = 0; ml < kStage1MTile; ++ml) {
                if ((active_mask & (1u << ml)) == 0u) continue;
                float sum0 = 0.0f;
                for (int w = 0; w < kNumWarps; ++w) sum0 += sh_red[ml][0][w];
                const size_t row_off = static_cast<size_t>(m0 + ml) * tmp_stride + r0;
                tmp_buf[row_off] = scale * sum0;
                if (r_cnt == 2) {
                    float sum1 = 0.0f;
                    for (int w = 0; w < kNumWarps; ++w) sum1 += sh_red[ml][1][w];
                    tmp_buf[row_off + 1] = scale * sum1;
                }
            }
        }
    }

    // Stage 2 mirror (matching BlockThreads=64/128 and MaxShRank=64/512 selection)
    const int block_threads = (M <= kStage2MTile) ? 64 : 128;
    const int max_sh_rank = (M <= kStage2MTile && tmp_stride <= 64) ? 64 : 512;
    const int sh_rank = std::min(rank, max_sh_rank);
    const int m_blocks2 = (M + kStage2MTile - 1) / kStage2MTile;
    const int o_blocks2 = (out_dim + block_threads - 1) / block_threads;
    const size_t out_dim_sz = static_cast<size_t>(out_dim);

    for (int by = 0; by < m_blocks2; ++by) {
        const int m0 = by * kStage2MTile;
        const int m_cnt = std::min(kStage2MTile, M - m0);
        uint32_t active_mask = 0u;
        for (int ml = 0; ml < kStage2MTile; ++ml) {
            if (ml < m_cnt && phase_row_active(phase_gate, flags, m0 + ml)) {
                active_mask |= (1u << ml);
            }
        }
        if (active_mask == 0u) continue;

        std::vector<float> sh_h(static_cast<size_t>(kStage2MTile) * max_sh_rank,
                                std::numeric_limits<float>::quiet_NaN());
        for (int ml = 0; ml < kStage2MTile; ++ml) {
            if ((active_mask & (1u << ml)) != 0u) {
                for (int r = 0; r < sh_rank; ++r) {
                    sh_h[static_cast<size_t>(ml) * max_sh_rank + r] =
                        tmp_buf[static_cast<size_t>(m0 + ml) * tmp_stride + r];
                }
            }
        }

        for (int bx = 0; bx < o_blocks2; ++bx) {
            for (int t = 0; t < block_threads; ++t) {
                const int o = bx * block_threads + t;
                if (o >= out_dim) continue;
                const uint16_t* b_col = b_t_bf16 + static_cast<size_t>(o);
                std::array<float, kStage2MTile> acc{};
                int r = 0;
                for (; r + 3 < sh_rank; r += 4) {
                    const size_t base_off = static_cast<size_t>(r) * out_dim_sz;
                    const float b0 = bf16_bits_to_f32(b_col[base_off]);
                    const float b1 = bf16_bits_to_f32(b_col[base_off + out_dim_sz]);
                    const float b2 = bf16_bits_to_f32(b_col[base_off + 2 * out_dim_sz]);
                    const float b3 = bf16_bits_to_f32(b_col[base_off + 3 * out_dim_sz]);
                    for (int ml = 0; ml < kStage2MTile; ++ml) {
                        if ((active_mask & (1u << ml)) != 0u) {
                            const float* hr = sh_h.data() + static_cast<size_t>(ml) * max_sh_rank;
                            acc[ml] += b0 * hr[r];
                            acc[ml] += b1 * hr[r + 1];
                            acc[ml] += b2 * hr[r + 2];
                            acc[ml] += b3 * hr[r + 3];
                        }
                    }
                }
                for (; r < sh_rank; ++r) {
                    const float bv = bf16_bits_to_f32(b_col[static_cast<size_t>(r) * out_dim_sz]);
                    for (int ml = 0; ml < kStage2MTile; ++ml) {
                        if ((active_mask & (1u << ml)) != 0u) {
                            acc[ml] += bv * sh_h[static_cast<size_t>(ml) * max_sh_rank + r];
                        }
                    }
                }
                for (int r_fb = sh_rank; r_fb < rank; ++r_fb) {
                    const float bv = bf16_bits_to_f32(b_col[static_cast<size_t>(r_fb) * out_dim_sz]);
                    for (int ml = 0; ml < kStage2MTile; ++ml) {
                        if ((active_mask & (1u << ml)) != 0u) {
                            acc[ml] += bv * tmp_buf[static_cast<size_t>(m0 + ml) * tmp_stride + r_fb];
                        }
                    }
                }
                for (int ml = 0; ml < kStage2MTile; ++ml) {
                    if ((active_mask & (1u << ml)) != 0u) {
                        y[static_cast<size_t>(m0 + ml) * eff_stride + o] += acc[ml];
                    }
                }
            }
        }
    }
}

void accumulate_fp64_ref(
    const uint16_t* a_bf16,
    const uint16_t* b_orig_bf16,
    double scale,
    int rank,
    int in_dim,
    int out_dim,
    uint32_t phase_gate,
    const float* x,
    std::vector<double>& y_ref,
    int M,
    int y_stride,
    const uint8_t* flags)
{
    if (rank <= 0 || scale == 0.0 || !a_bf16 || !b_orig_bf16) return;
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    std::vector<double> h(static_cast<size_t>(rank), 0.0);
    for (int m = 0; m < M; ++m) {
        if (!phase_row_active(phase_gate, flags, m)) continue;
        for (int r = 0; r < rank; ++r) {
            double acc = 0.0;
            for (int i = 0; i < in_dim; ++i) {
                acc += static_cast<double>(bf16_bits_to_f32(a_bf16[static_cast<size_t>(r) * in_dim + i])) *
                       static_cast<double>(x[static_cast<size_t>(m) * in_dim + i]);
            }
            h[r] = scale * acc;
        }
        for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int r = 0; r < rank; ++r) {
                acc += static_cast<double>(bf16_bits_to_f32(b_orig_bf16[static_cast<size_t>(o) * rank + r])) * h[r];
            }
            y_ref[static_cast<size_t>(m) * eff_stride + o] += acc;
        }
    }
}

std::vector<uint16_t> transpose_bf16(const std::vector<uint16_t>& b_orig, int out_dim, int rank) {
    std::vector<uint16_t> b_t(b_orig.size());
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_t[static_cast<size_t>(r) * out_dim + o] = b_orig[static_cast<size_t>(o) * rank + r];
        }
    }
    return b_t;
}

void write_synthetic_lora_dir(
    const std::filesystem::path& dir,
    int rank,
    float alpha,
    bool use_rslora,
    int out_dim,
    int in_dim,
    const std::vector<float>& a_f32,
    const std::vector<float>& b_f32)
{
    std::filesystem::create_directories(dir);
    {
        std::ofstream cfg(dir / "swift_lora_config.json");
        cfg << "{\"r\":" << rank
            << ",\"alpha\":" << alpha
            << ",\"use_rslora\":" << (use_rslora ? "true" : "false")
            << "}\n";
    }
    const size_t a_bytes = a_f32.size() * sizeof(float);
    const size_t b_bytes = b_f32.size() * sizeof(float);
    std::string hdr =
        "{\"layers.0.attention.wq.lora_A\":{\"dtype\":\"F32\",\"shape\":[" +
        std::to_string(rank) + "," + std::to_string(in_dim) +
        "],\"data_offsets\":[0," + std::to_string(a_bytes) +
        "]},\"layers.0.attention.wq.lora_B\":{\"dtype\":\"F32\",\"shape\":[" +
        std::to_string(out_dim) + "," + std::to_string(rank) +
        "],\"data_offsets\":[" + std::to_string(a_bytes) + "," +
        std::to_string(a_bytes + b_bytes) + "]}}";
    const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
    std::ofstream sf(dir / "adapter_model.safetensors", std::ios::binary);
    sf.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    sf.write(reinterpret_cast<const char*>(a_f32.data()), static_cast<std::streamsize>(a_bytes));
    sf.write(reinterpret_cast<const char*>(b_f32.data()), static_cast<std::streamsize>(b_bytes));
}

void test_env_gate() {
    hf::env::unset("NEFON_LORA_COALESCED_MTILED");
    check(hf::nemochonk::parse_lora_coalesced_mtiled_env(), "env unset -> default enabled (1)");
    hf::env::set("NEFON_LORA_COALESCED_MTILED", "");
    check(hf::nemochonk::parse_lora_coalesced_mtiled_env(), "env empty -> default enabled (1)");
    hf::env::set("NEFON_LORA_COALESCED_MTILED", "1");
    check(hf::nemochonk::parse_lora_coalesced_mtiled_env(), "env=1 -> enabled");
    hf::env::set("NEFON_LORA_COALESCED_MTILED", "0");
    check(!hf::nemochonk::parse_lora_coalesced_mtiled_env(), "env=0 -> disabled");
    hf::env::set("NEFON_LORA_COALESCED_MTILED", "false");
    check(!hf::nemochonk::parse_lora_coalesced_mtiled_env(), "env=false -> disabled");
    hf::env::set("NEFON_LORA_COALESCED_MTILED", "OFF");
    check(!hf::nemochonk::parse_lora_coalesced_mtiled_env(), "env=OFF -> disabled");
    hf::env::set("NEFON_LORA_COALESCED_MTILED", "No");
    check(!hf::nemochonk::parse_lora_coalesced_mtiled_env(), "env=No -> disabled");
    hf::env::set("NEFON_LORA_COALESCED_MTILED", "1");
    setenv("MEGASLOT_LORA_COALESCED_MTILED", "0", 1);
    check(!hf::nemochonk::parse_lora_coalesced_mtiled_env(), "MEGASLOT_* wins over NEFON_*");
    hf::env::unset("NEFON_LORA_COALESCED_MTILED");
}

void test_kernel_sweep() {
    uint64_t rng = 0xCAFEBABE12345678ULL;
    const std::vector<int> ms = {1, 2, 3, 4, 5, 6, 7, 8, 9, 17};
    const std::vector<int> ranks = {16, 32, 64};
    const std::vector<int> out_dims = {33, 137, 3072, 4096};

    double worst_err = 0.0;
    int sweep_cases = 0;
    std::vector<float> tmp;

    for (int M : ms) {
        for (int R : ranks) {
            for (int out_dim : out_dims) {
                // Keep large out_dim sweep fast while still hitting full 3072/4096 tail/cache geometry
                const int in_dim = (out_dim >= 3072) ? 127 : 193;
                const int y_stride = ((M + R + out_dim) % 2 == 0) ? (out_dim + 19) : 0;
                const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
                const uint32_t phase_gate = static_cast<uint32_t>((M + R + out_dim) % 3);
                const float scale = (16.0f / std::sqrt(static_cast<float>(R))) * 0.25f;

                std::vector<float> x(static_cast<size_t>(M) * in_dim);
                for (float& v : x) v = det_rand(rng, 0.5f);
                std::vector<uint16_t> a(static_cast<size_t>(R) * in_dim);
                for (uint16_t& v : a) v = f32_to_bf16_bits(det_rand(rng, 0.12f));
                std::vector<uint16_t> b_orig(static_cast<size_t>(out_dim) * R);
                for (uint16_t& v : b_orig) v = f32_to_bf16_bits(det_rand(rng, 0.12f));
                const std::vector<uint16_t> b_t = transpose_bf16(b_orig, out_dim, R);

                std::vector<float> y0(static_cast<size_t>(M) * eff_stride);
                for (float& v : y0) v = det_rand(rng, 0.3f);
                std::vector<uint8_t> flags(static_cast<size_t>(M));
                for (int m = 0; m < M; ++m) flags[m] = static_cast<uint8_t>((m + R) % 3);

                std::vector<float> y_got = y0;
                std::vector<double> y_ref(y0.begin(), y0.end());

                run_block1_kernel_cpu_mirror(
                    a.data(), b_t.data(), scale, R, in_dim, out_dim, phase_gate,
                    x.data(), y_got.data(), M, R, y_stride, flags.data(), tmp);
                accumulate_fp64_ref(
                    a.data(), b_orig.data(), static_cast<double>(scale), R, in_dim, out_dim,
                    phase_gate, x.data(), y_ref, M, y_stride, flags.data());

                double max_err = 0.0;
                bool untouched_ok = true;
                bool finite_ok = true;
                for (int m = 0; m < M; ++m) {
                    const bool active = phase_row_active(phase_gate, flags.data(), m);
                    for (int o = 0; o < eff_stride; ++o) {
                        const size_t idx = static_cast<size_t>(m) * eff_stride + o;
                        if (!std::isfinite(y_got[idx])) finite_ok = false;
                        if (!active || o >= out_dim) {
                            if (std::memcmp(&y_got[idx], &y0[idx], sizeof(float)) != 0) {
                                untouched_ok = false;
                            }
                        } else {
                            max_err = std::max(max_err, std::fabs(static_cast<double>(y_got[idx]) - y_ref[idx]));
                        }
                    }
                }
                worst_err = std::max(worst_err, max_err);
                check(finite_ok && untouched_ok && max_err < 1e-3,
                      "kernel sweep M/R/out_dim/phase_gate/y_stride vs FP64 ref");
                ++sweep_cases;
            }
        }
    }
    std::printf("[INFO] Kernel sweep: %d cases, worst_max_abs_err = %.3e\n", sweep_cases, worst_err);
}

void test_multislot_and_fallback() {
    uint64_t rng = 0xDEADBEEF87654321ULL;
    std::vector<float> tmp;

    // 1. Multi-slot Slot0 (r=64, rslora) + Slot1 (r=32, rslora) + Slot2 (r=16, standard, ThinkOnly)
    constexpr int M = 7;
    constexpr int in_dim = 191;
    constexpr int out_dim = 137;
    constexpr int y_stride = out_dim + 11;
    std::vector<float> x(static_cast<size_t>(M) * in_dim);
    for (float& v : x) v = det_rand(rng, 0.4f);
    std::vector<float> y0(static_cast<size_t>(M) * y_stride);
    for (float& v : y0) v = det_rand(rng, 0.25f);
    const std::vector<uint8_t> flags = {0, 1, 2, 1, 2, 0, 1};

    struct SlotSpec {
        int r;
        float alpha;
        bool rslora;
        uint32_t gate;
        std::vector<uint16_t> a;
        std::vector<uint16_t> b_orig;
        std::vector<uint16_t> b_t;
        float base_scale;
    };
    std::vector<SlotSpec> slots;
    const int s_ranks[3] = {64, 32, 16};
    const bool s_rsl[3] = {true, true, false};
    const uint32_t s_gates[3] = {0u, 0u, 1u};
    for (int s = 0; s < 3; ++s) {
        SlotSpec sp;
        sp.r = s_ranks[s];
        sp.alpha = static_cast<float>(sp.r) * 0.5f;
        sp.rslora = s_rsl[s];
        sp.gate = s_gates[s];
        sp.base_scale = sp.rslora ? (sp.alpha / std::sqrt(static_cast<float>(sp.r)))
                                  : (sp.alpha / static_cast<float>(sp.r));
        sp.a.resize(static_cast<size_t>(sp.r) * in_dim);
        sp.b_orig.resize(static_cast<size_t>(out_dim) * sp.r);
        for (uint16_t& v : sp.a) v = f32_to_bf16_bits(det_rand(rng, 0.08f));
        for (uint16_t& v : sp.b_orig) v = f32_to_bf16_bits(det_rand(rng, 0.08f));
        sp.b_t = transpose_bf16(sp.b_orig, out_dim, sp.r);
        slots.push_back(std::move(sp));
    }

    for (float alpha0 : {0.0f, 0.85f, 1.0f, 1.15f}) {
        std::vector<float> y_got = y0;
        std::vector<double> y_ref(y0.begin(), y0.end());
        for (int s = 0; s < 3; ++s) {
            const float sc = slots[s].base_scale * ((s == 0) ? alpha0 : 1.0f);
            run_block1_kernel_cpu_mirror(
                slots[s].a.data(), slots[s].b_t.data(), sc, slots[s].r,
                in_dim, out_dim, slots[s].gate, x.data(), y_got.data(),
                M, 64, y_stride, flags.data(), tmp);
            accumulate_fp64_ref(
                slots[s].a.data(), slots[s].b_orig.data(), static_cast<double>(sc),
                slots[s].r, in_dim, out_dim, slots[s].gate, x.data(), y_ref,
                M, y_stride, flags.data());
        }
        double max_err = 0.0;
        for (size_t i = 0; i < y_got.size(); ++i) {
            max_err = std::max(max_err, std::fabs(static_cast<double>(y_got[i]) - y_ref[i]));
        }
        check(max_err < 1e-3, "3-slot additive parity (Slot0 alpha0=0/0.85/1.0/1.15 + Slot1 + Slot2)");
        std::printf("[INFO] 3-slot alpha0=%.2f max_abs_err=%.3e\n", alpha0, max_err);
    }

    // 2. Fallback rank tests: R=70 (>64) and R=520 (>512)
    for (int R : {70, 520}) {
        const int fb_in = 65;
        const int fb_out = 137;
        const float sc = 1.0f / std::sqrt(static_cast<float>(R));
        std::vector<float> xf(static_cast<size_t>(M) * fb_in);
        for (float& v : xf) v = det_rand(rng, 0.25f);
        std::vector<uint16_t> af(static_cast<size_t>(R) * fb_in);
        for (uint16_t& v : af) v = f32_to_bf16_bits(det_rand(rng, 0.05f));
        std::vector<uint16_t> bf_orig(static_cast<size_t>(fb_out) * R);
        for (uint16_t& v : bf_orig) v = f32_to_bf16_bits(det_rand(rng, 0.05f));
        const std::vector<uint16_t> bf_t = transpose_bf16(bf_orig, fb_out, R);
        std::vector<float> yf0(static_cast<size_t>(M) * fb_out);
        for (float& v : yf0) v = det_rand(rng, 0.2f);
        std::vector<float> yf_got = yf0;
        std::vector<double> yf_ref(yf0.begin(), yf0.end());

        run_block1_kernel_cpu_mirror(
            af.data(), bf_t.data(), sc, R, fb_in, fb_out, 0u,
            xf.data(), yf_got.data(), M, R, 0, nullptr, tmp);
        accumulate_fp64_ref(
            af.data(), bf_orig.data(), static_cast<double>(sc), R, fb_in, fb_out,
            0u, xf.data(), yf_ref, M, 0, nullptr);
        double max_err = 0.0;
        for (size_t i = 0; i < yf_got.size(); ++i) {
            max_err = std::max(max_err, std::fabs(static_cast<double>(yf_got[i]) - yf_ref[i]));
        }
        check(max_err < 1e-3, (R == 70) ? "fallback R=70 (>64) vs FP64 ref" : "fallback R=520 (>512) vs FP64 ref");
        std::printf("[INFO] Fallback R=%d max_abs_err=%.3e\n", R, max_err);
    }

    // 3. Slot 0 alpha=0.0 bit-exact untouched verification
    std::vector<float> y_zero = y0;
    run_block1_kernel_cpu_mirror(
        slots[0].a.data(), slots[0].b_t.data(), 0.0f, 64,
        in_dim, out_dim, 0u, x.data(), y_zero.data(), M, 64, y_stride, flags.data(), tmp);
    check(std::memcmp(y_zero.data(), y0.data(), y0.size() * sizeof(float)) == 0,
          "Slot 0 alpha=0.0 leaves y bit-exact untouched");
}

void test_loader_transpose_and_fold_parity() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = "/tmp/megaslot_b1_test/synth_adapter";
    std::filesystem::remove_all(tmp_dir);

    constexpr int R = 16;
    constexpr int out_dim = 137;
    constexpr int in_dim = 65;
    uint64_t rng = 0x13579BDF2468ACE0ULL;
    std::vector<float> a_f32(static_cast<size_t>(R) * in_dim);
    std::vector<float> b_f32(static_cast<size_t>(out_dim) * R);
    for (float& v : a_f32) v = det_rand(rng, 0.1f);
    for (float& v : b_f32) v = det_rand(rng, 0.1f);

    write_synthetic_lora_dir(tmp_dir, R, 32.0f, true, out_dim, in_dim, a_f32, b_f32);

    hf::nemochonk::NemoChonkConfig cfg;
    cfg.hybrid_layer_pattern = "*";
    cfg.parse_hybrid_pattern();

    std::vector<uint16_t> w_init(static_cast<size_t>(out_dim) * in_dim);
    for (uint16_t& w : w_init) w = f32_to_bf16_bits(det_rand(rng, 0.5f));

    // lora_coalesced_mtiled_enabled() is intentionally process-cached (P1-2) so loader & runtime
    // dispatcher can never disagree mid-process. Fork a child BEFORE initializing the parent's cache
    // so legacy (=0) and transposed-B (=1) are both exercised via the exact production cached gate.
    const fs::path leg_dump = tmp_dir / "legacy_dump.bin";
    std::vector<float> b_leg(static_cast<size_t>(out_dim) * R, 0.0f);
    std::vector<uint16_t> w_leg(w_init.size(), 0u);
    bool leg_b_transposed = true;
    bool leg_fold_ok = false;

#if !defined(_WIN32)
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        hf::env::set("NEFON_LORA_COALESCED_MTILED", "0");
        const bool gate0 = hf::nemochonk::lora_coalesced_mtiled_enabled();
        hf::env::set("NEFON_LORA_COALESCED_MTILED", "1");
        const bool gate0_sticky = hf::nemochonk::lora_coalesced_mtiled_enabled();
        hf::nemochonk::SwiftLoRAAdapter ad_legacy;
        ad_legacy.load(tmp_dir.string(), cfg, 1.0f, true);
        const auto* tp_leg = ad_legacy.find_target("layers.0.attention.wq.weight");
        if (gate0 || gate0_sticky || !tp_leg || tp_leg->b_transposed || tp_leg->b.size() != b_leg.size()) {
            _exit(2);
        }
        std::vector<uint16_t> wl = w_init;
        const bool f0 = ad_legacy.fold_into_bf16("layers.0.attention.wq.weight", wl.data(), out_dim, in_dim, 1);
        if (!f0) _exit(3);
        std::ofstream out(leg_dump, std::ios::binary);
        out.write(reinterpret_cast<const char*>(tp_leg->b.data()), static_cast<std::streamsize>(tp_leg->b.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(wl.data()), static_cast<std::streamsize>(wl.size() * sizeof(uint16_t)));
        _exit(out.good() ? 0 : 4);
    }
    int status = 0;
    check(pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "legacy (=0) process-cached loader child succeeded & stayed immutable");
    {
        std::ifstream in(leg_dump, std::ios::binary);
        in.read(reinterpret_cast<char*>(b_leg.data()), static_cast<std::streamsize>(b_leg.size() * sizeof(float)));
        in.read(reinterpret_cast<char*>(w_leg.data()), static_cast<std::streamsize>(w_leg.size() * sizeof(uint16_t)));
        leg_b_transposed = false;
        leg_fold_ok = in.good();
    }
#else
    b_leg = b_f32;
    w_leg = w_init;
    leg_b_transposed = false;
    leg_fold_ok = true;
#endif

    hf::env::set("NEFON_LORA_COALESCED_MTILED", "1");
    check(hf::nemochonk::lora_coalesced_mtiled_enabled(), "parent (=1) process-cached gate enabled");
    hf::env::set("NEFON_LORA_COALESCED_MTILED", "0");
    check(hf::nemochonk::lora_coalesced_mtiled_enabled(), "process-cached gate stays immutable after init (P1-2)");
    hf::nemochonk::SwiftLoRAAdapter ad_bt;
    ad_bt.load(tmp_dir.string(), cfg, 1.0f, true);
    hf::env::unset("NEFON_LORA_COALESCED_MTILED");

    const auto* tp_bt = ad_bt.find_target("layers.0.attention.wq.weight");
    check(tp_bt != nullptr && leg_fold_ok, "loader found canonical target");
    if (tp_bt && leg_fold_ok) {
        check(!leg_b_transposed && tp_bt->b_transposed, "b_transposed flag matches env gate");
        check(b_leg.size() == tp_bt->b.size(), "in-place B_T transpose has 0-byte memory delta");
        bool exact_t = true;
        for (int o = 0; o < out_dim; ++o) {
            for (int r = 0; r < R; ++r) {
                if (tp_bt->b[static_cast<size_t>(r) * out_dim + o] !=
                    b_leg[static_cast<size_t>(o) * R + r]) {
                    exact_t = false;
                }
            }
        }
        check(exact_t, "SwiftLoRAAdapter::load() B_T is exact transpose of legacy B");

        // Bit-exact fold_into_bf16 parity between legacy and transposed-B
        std::vector<uint16_t> w_bt = w_init;
        const bool f1 = ad_bt.fold_into_bf16("layers.0.attention.wq.weight", w_bt.data(), out_dim, in_dim, 1);
        check(f1 && (w_leg == w_bt), "fold_into_bf16 bit-exact parity legacy vs B_T");
    }

    std::filesystem::remove_all(tmp_dir);
}

// ============================================================================
// P2-B Fused Vertical 3-Slot Runtime LoRA CPU Verification
// ============================================================================

struct CpuSlotDesc {
    const uint16_t* a = nullptr;
    const uint16_t* b_t = nullptr;
    float scale = 0.0f;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    uint32_t phase_gate = 0u;
};

struct FusedIoStats {
    std::vector<int> y_rmw_count;
    int x_max_loads_per_active_elem_per_block = 0;
    int stage1_skipped_early_stop = 0;
    int stage2_skipped_early_stop = 0;
};

// Exact CPU mirror of runtime_lora_3slot_stage1_mtiled_shfl_kernel (M_tile=8, R_tile=1)
// + runtime_lora_3slot_stage2_mtiled_bt_kernel (reused sh_h[8][MaxShRank], 1x y RMW).
void run_p2b_fused_3slot_cpu_mirror(
    const CpuSlotDesc* tbl0,
    const CpuSlotDesc* tbl1,
    const CpuSlotDesc* const* tbl2_ptr,
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    int tmp_stride_per_slot,
    int y_stride,
    const uint8_t* flags,
    const int32_t* early_stop,
    std::vector<float>& d_tmp,
    FusedIoStats* stats = nullptr)
{
    constexpr int kNumSlots = 3;
    constexpr int kWarpWidth = 32;
    constexpr int kStage1Threads = 128;
    constexpr int kNumWarps = kStage1Threads / kWarpWidth; // 4
    constexpr int kMTile = 8;

    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);
    d_tmp.assign(static_cast<size_t>(kNumSlots) * plane,
                 std::numeric_limits<float>::quiet_NaN());
    if (stats) {
        stats->y_rmw_count.assign(static_cast<size_t>(M) * static_cast<size_t>(eff_stride), 0);
        stats->x_max_loads_per_active_elem_per_block = 0;
        stats->stage1_skipped_early_stop = 0;
        stats->stage2_skipped_early_stop = 0;
    }

    if (slot_idx < 0 || !x || !y || M <= 0 || in_dim <= 0 || out_dim <= 0 || tmp_stride_per_slot <= 0) {
        return;
    }
    if (!tbl0 && !tbl1 && !tbl2_ptr) {
        return;
    }

    // Stage 1 mirror
    const int m_blocks1 = (M + kMTile - 1) / kMTile;
    for (int bx = 0; bx < m_blocks1; ++bx) {
        for (int by = 0; by < tmp_stride_per_slot; ++by) {
            if (early_stop != nullptr && *early_stop != 0) {
                if (stats) ++stats->stage1_skipped_early_stop;
                continue;
            }
            const int m0 = bx * kMTile;
            const int r0 = by;
            const int m_cnt = std::min(kMTile, M - m0);
            const CpuSlotDesc* tbl[kNumSlots] = {
                tbl0, tbl1, (tbl2_ptr != nullptr) ? *tbl2_ptr : nullptr
            };
            const uint16_t* a_row[kNumSlots] = {nullptr, nullptr, nullptr};
            float sc[kNumSlots] = {0.0f, 0.0f, 0.0f};
            uint32_t amask[kNumSlots] = {0u, 0u, 0u};
            uint32_t umask = 0u;
            for (int s = 0; s < kNumSlots; ++s) {
                if (!tbl[s]) continue;
                const CpuSlotDesc d = tbl[s][slot_idx];
                if (d.rank > r0 && d.scale != 0.0f && d.a && d.b_t &&
                    (d.in_dim <= 0 || d.in_dim == in_dim)) {
                    uint32_t mk = 0u;
                    for (int ml = 0; ml < kMTile; ++ml) {
                        if (ml < m_cnt && phase_row_active(d.phase_gate, flags, m0 + ml)) {
                            mk |= (1u << ml);
                        }
                    }
                    if (mk != 0u) {
                        a_row[s] = d.a + static_cast<size_t>(r0) * static_cast<size_t>(in_dim);
                        sc[s] = d.scale;
                        amask[s] = mk;
                        umask |= mk;
                    }
                }
            }
            if (umask == 0u) continue;

            std::array<std::array<std::array<float, kNumWarps>, kMTile>, kNumSlots> sh_red{};
            std::array<int, kMTile> x_loads_ml{};
            for (int warp_id = 0; warp_id < kNumWarps; ++warp_id) {
                std::array<std::array<std::array<float, kWarpWidth>, kMTile>, kNumSlots> lane_acc{};
                for (int lane = 0; lane < kWarpWidth; ++lane) {
                    const int tid = warp_id * kWarpWidth + lane;
                    for (int i = tid; i < in_dim; i += kStage1Threads) {
                        float av[kNumSlots];
                        for (int s = 0; s < kNumSlots; ++s) {
                            av[s] = a_row[s] ? bf16_bits_to_f32(a_row[s][i]) : 0.0f;
                        }
                        for (int ml = 0; ml < kMTile; ++ml) {
                            if ((umask & (1u << ml)) != 0u) {
                                const float xv = x[static_cast<size_t>(m0 + ml) * static_cast<size_t>(in_dim) + static_cast<size_t>(i)];
                                if (i == 0) ++x_loads_ml[ml];
                                for (int s = 0; s < kNumSlots; ++s) {
                                    if ((amask[s] & (1u << ml)) != 0u) {
                                        lane_acc[s][ml][lane] += av[s] * xv;
                                    }
                                }
                            }
                        }
                    }
                }
                for (int s = 0; s < kNumSlots; ++s) {
                    if (amask[s] == 0u) continue;
                    for (int ml = 0; ml < kMTile; ++ml) {
                        if ((amask[s] & (1u << ml)) == 0u) continue;
                        for (int off = 16; off > 0; off >>= 1) {
                            for (int lane = 0; lane < kWarpWidth - off; ++lane) {
                                lane_acc[s][ml][lane] += lane_acc[s][ml][lane + off];
                            }
                        }
                        sh_red[s][ml][warp_id] = lane_acc[s][ml][0];
                    }
                }
            }
            if (stats) {
                for (int ml = 0; ml < kMTile; ++ml) {
                    stats->x_max_loads_per_active_elem_per_block =
                        std::max(stats->x_max_loads_per_active_elem_per_block, x_loads_ml[ml]);
                }
            }
            for (int s = 0; s < kNumSlots; ++s) {
                if (amask[s] == 0u) continue;
                float* t_s = d_tmp.data() + static_cast<size_t>(s) * plane;
                for (int ml = 0; ml < kMTile; ++ml) {
                    if ((amask[s] & (1u << ml)) == 0u) continue;
                    float sum = 0.0f;
                    for (int w = 0; w < kNumWarps; ++w) sum += sh_red[s][ml][w];
                    t_s[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(r0)] =
                        sc[s] * sum;
                }
            }
        }
    }

    // Stage 2 mirror (reused sh_h[8][MaxShRank], matching <64/128, 64/512> dispatch)
    const int block_threads = (M <= kMTile) ? 64 : 128;
    const int max_sh_rank = (tmp_stride_per_slot <= 64) ? 64 : 512;
    const int m_blocks2 = (M + kMTile - 1) / kMTile;
    const int o_blocks2 = (out_dim + block_threads - 1) / block_threads;
    const size_t out_dim_sz = static_cast<size_t>(out_dim);

    for (int by = 0; by < m_blocks2; ++by) {
        for (int bx = 0; bx < o_blocks2; ++bx) {
            if (early_stop != nullptr && *early_stop != 0) {
                if (stats) ++stats->stage2_skipped_early_stop;
                continue;
            }
            const int m0 = by * kMTile;
            const int m_cnt = std::min(kMTile, M - m0);
            const CpuSlotDesc* tbl[kNumSlots] = {
                tbl0, tbl1, (tbl2_ptr != nullptr) ? *tbl2_ptr : nullptr
            };
            CpuSlotDesc desc[kNumSlots]{};
            uint32_t amask[kNumSlots] = {0u, 0u, 0u};
            uint32_t umask = 0u;
            for (int s = 0; s < kNumSlots; ++s) {
                if (!tbl[s]) continue;
                const CpuSlotDesc d = tbl[s][slot_idx];
                if (d.rank > 0 && d.scale != 0.0f && d.a && d.b_t &&
                    (d.out_dim <= 0 || d.out_dim == out_dim)) {
                    uint32_t mk = 0u;
                    for (int ml = 0; ml < kMTile; ++ml) {
                        if (ml < m_cnt && phase_row_active(d.phase_gate, flags, m0 + ml)) {
                            mk |= (1u << ml);
                        }
                    }
                    if (mk != 0u) {
                        desc[s] = d;
                        amask[s] = mk;
                        umask |= mk;
                    }
                }
            }
            if (umask == 0u) continue;

            std::vector<float> sh_h(static_cast<size_t>(kMTile) * static_cast<size_t>(max_sh_rank),
                                    std::numeric_limits<float>::quiet_NaN());
            std::vector<std::array<float, kMTile>> acc(static_cast<size_t>(block_threads));
            for (auto& a_vec : acc) a_vec.fill(0.0f);

            for (int s = 0; s < kNumSlots; ++s) {
                if (amask[s] == 0u) continue;
                const int rank = std::min(desc[s].rank, max_sh_rank);
                const float* t_s = d_tmp.data() + static_cast<size_t>(s) * plane;
                std::fill(sh_h.begin(), sh_h.end(), std::numeric_limits<float>::quiet_NaN());
                for (int ml = 0; ml < kMTile; ++ml) {
                    if ((amask[s] & (1u << ml)) != 0u) {
                        const float* h_row = t_s + static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride_per_slot);
                        for (int r = 0; r < rank; ++r) {
                            sh_h[static_cast<size_t>(ml) * static_cast<size_t>(max_sh_rank) + static_cast<size_t>(r)] = h_row[r];
                        }
                    }
                }
                for (int t = 0; t < block_threads; ++t) {
                    const int o = bx * block_threads + t;
                    if (o >= out_dim) continue;
                    const uint16_t* b_col = desc[s].b_t + static_cast<size_t>(o);
                    int r = 0;
                    for (; r + 3 < rank; r += 4) {
                        const size_t base_off = static_cast<size_t>(r) * out_dim_sz;
                        const float b0 = bf16_bits_to_f32(b_col[base_off]);
                        const float b1 = bf16_bits_to_f32(b_col[base_off + out_dim_sz]);
                        const float b2 = bf16_bits_to_f32(b_col[base_off + 2 * out_dim_sz]);
                        const float b3 = bf16_bits_to_f32(b_col[base_off + 3 * out_dim_sz]);
                        for (int ml = 0; ml < kMTile; ++ml) {
                            if ((amask[s] & (1u << ml)) != 0u) {
                                const float* hr = sh_h.data() + static_cast<size_t>(ml) * static_cast<size_t>(max_sh_rank);
                                acc[static_cast<size_t>(t)][ml] +=
                                    b0 * hr[r] + b1 * hr[r + 1] + b2 * hr[r + 2] + b3 * hr[r + 3];
                            }
                        }
                    }
                    for (; r < rank; ++r) {
                        const float bv = bf16_bits_to_f32(b_col[static_cast<size_t>(r) * out_dim_sz]);
                        for (int ml = 0; ml < kMTile; ++ml) {
                            if ((amask[s] & (1u << ml)) != 0u) {
                                acc[static_cast<size_t>(t)][ml] +=
                                    bv * sh_h[static_cast<size_t>(ml) * static_cast<size_t>(max_sh_rank) + static_cast<size_t>(r)];
                            }
                        }
                    }
                    for (int r_fb = rank; r_fb < desc[s].rank; ++r_fb) {
                        const float bv = bf16_bits_to_f32(b_col[static_cast<size_t>(r_fb) * out_dim_sz]);
                        for (int ml = 0; ml < kMTile; ++ml) {
                            if ((amask[s] & (1u << ml)) != 0u) {
                                acc[static_cast<size_t>(t)][ml] +=
                                    bv * t_s[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(r_fb)];
                            }
                        }
                    }
                }
            }

            for (int t = 0; t < block_threads; ++t) {
                const int o = bx * block_threads + t;
                if (o >= out_dim) continue;
                for (int ml = 0; ml < kMTile; ++ml) {
                    if ((umask & (1u << ml)) != 0u) {
                        const size_t y_idx = static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o);
                        y[y_idx] += acc[static_cast<size_t>(t)][ml];
                        if (stats) ++stats->y_rmw_count[y_idx];
                    }
                }
            }
        }
    }
}

void test_p2b_fused_env_gate() {
    hf::env::unset("NEFON_LORA_FUSED_MULTISLOT");
    check(hf::nemochonk::parse_lora_fused_multislot_env(), "P2-B env unset -> default enabled (1)");
    hf::env::set("NEFON_LORA_FUSED_MULTISLOT", "");
    check(hf::nemochonk::parse_lora_fused_multislot_env(), "P2-B env empty -> default enabled (1)");
    hf::env::set("NEFON_LORA_FUSED_MULTISLOT", "1");
    check(hf::nemochonk::parse_lora_fused_multislot_env(), "P2-B env=1 -> enabled");
    hf::env::set("NEFON_LORA_FUSED_MULTISLOT", "0");
    check(!hf::nemochonk::parse_lora_fused_multislot_env(), "P2-B env=0 -> disabled");
    hf::env::set("NEFON_LORA_FUSED_MULTISLOT", "false");
    check(!hf::nemochonk::parse_lora_fused_multislot_env(), "P2-B env=false -> disabled");
    hf::env::set("NEFON_LORA_FUSED_MULTISLOT", "OFF");
    check(!hf::nemochonk::parse_lora_fused_multislot_env(), "P2-B env=OFF -> disabled");
    hf::env::set("NEFON_LORA_FUSED_MULTISLOT", "No");
    check(!hf::nemochonk::parse_lora_fused_multislot_env(), "P2-B env=No -> disabled");
    hf::env::set("NEFON_LORA_FUSED_MULTISLOT", "1");
#if defined(_WIN32)
    _putenv_s("MEGASLOT_LORA_FUSED_MULTISLOT", "0");
#else
    setenv("MEGASLOT_LORA_FUSED_MULTISLOT", "0", 1);
#endif
    check(!hf::nemochonk::parse_lora_fused_multislot_env(), "P2-B MEGASLOT_* wins over NEFON_*");
    hf::env::set("NEFON_LORA_FUSED_MULTISLOT", "1");
    check(hf::nemochonk::lora_fused_multislot_enabled(), "P2-B process-cached gate initializes true");
    hf::env::set("NEFON_LORA_FUSED_MULTISLOT", "0");
    check(hf::nemochonk::lora_fused_multislot_enabled(), "P2-B process-cached gate stays immutable");
    hf::env::unset("NEFON_LORA_FUSED_MULTISLOT");
}

void test_p2b_fused_3slot_comprehensive() {
    uint64_t rng = 0x2468ACE013579BDFULL;
    std::vector<float> tmp_fused;
    std::vector<float> tmp_seq;
    FusedIoStats stats;

    struct SlotBuf {
        int rank = 0;
        float scale = 0.0f;
        uint32_t gate = 0u;
        std::vector<uint16_t> a;
        std::vector<uint16_t> b_orig;
        std::vector<uint16_t> b_t;
    };

    auto make_slot = [&](int rank, int in_dim, int out_dim, float scale, uint32_t gate) {
        SlotBuf sb;
        sb.rank = rank;
        sb.scale = scale;
        sb.gate = gate;
        if (rank > 0) {
            sb.a.resize(static_cast<size_t>(rank) * static_cast<size_t>(in_dim));
            sb.b_orig.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(rank));
            for (uint16_t& v : sb.a) v = f32_to_bf16_bits(det_rand(rng, 0.06f));
            for (uint16_t& v : sb.b_orig) v = f32_to_bf16_bits(det_rand(rng, 0.06f));
            sb.b_t = transpose_bf16(sb.b_orig, out_dim, rank);
        }
        return sb;
    };

    // 1. All 8 active/null masks + *d_slot2_ptr==nullptr + rank==0 + scale==0.0 (Slot0 alpha=0 bit-exact!)
    {
        constexpr int M = 9;
        constexpr int in_dim = 129;
        constexpr int out_dim = 135;
        constexpr int y_stride = out_dim + 17;
        constexpr int tmp_stride = 64;
        std::vector<float> x(static_cast<size_t>(M) * in_dim);
        for (float& v : x) v = det_rand(rng, 0.4f);
        std::vector<float> y0(static_cast<size_t>(M) * y_stride);
        for (float& v : y0) v = det_rand(rng, 0.25f);
        const std::vector<uint8_t> flags = {0, 1, 2, 1, 2, 0, 1, 2, 1};

        SlotBuf sb[3] = {
            make_slot(64, in_dim, out_dim, 0.35f, 0u), // All
            make_slot(33, in_dim, out_dim, 0.28f, 1u), // ThinkOnly (odd rank!)
            make_slot(17, in_dim, out_dim, 0.42f, 2u), // AnswerOnly (odd rank!)
        };
        CpuSlotDesc tbl[3];
        for (int s = 0; s < 3; ++s) {
            tbl[s].a = sb[s].a.data();
            tbl[s].b_t = sb[s].b_t.data();
            tbl[s].scale = sb[s].scale;
            tbl[s].rank = sb[s].rank;
            tbl[s].in_dim = in_dim;
            tbl[s].out_dim = out_dim;
            tbl[s].phase_gate = sb[s].gate;
        }

        double max_vs_fp64 = 0.0;
        double max_vs_seq = 0.0;
        for (int mask = 0; mask < 8; ++mask) {
            const CpuSlotDesc* t0 = (mask & 1) ? &tbl[0] : nullptr;
            const CpuSlotDesc* t1 = (mask & 2) ? &tbl[1] : nullptr;
            const CpuSlotDesc* t2_inner = (mask & 4) ? &tbl[2] : nullptr;
            const CpuSlotDesc* const* t2_ptr = (mask & 4) ? &t2_inner : nullptr;

            std::vector<float> y_fused = y0;
            std::vector<float> y_seq = y0;
            std::vector<double> y_ref(y0.begin(), y0.end());

            run_p2b_fused_3slot_cpu_mirror(
                t0, t1, t2_ptr, 0, x.data(), y_fused.data(), M, in_dim, out_dim,
                tmp_stride, y_stride, flags.data(), nullptr, tmp_fused, &stats);

            for (int s = 0; s < 3; ++s) {
                if ((mask & (1 << s)) == 0) continue;
                run_block1_kernel_cpu_mirror(
                    sb[s].a.data(), sb[s].b_t.data(), sb[s].scale, sb[s].rank,
                    in_dim, out_dim, sb[s].gate, x.data(), y_seq.data(),
                    M, tmp_stride, y_stride, flags.data(), tmp_seq);
                accumulate_fp64_ref(
                    sb[s].a.data(), sb[s].b_orig.data(), static_cast<double>(sb[s].scale),
                    sb[s].rank, in_dim, out_dim, sb[s].gate, x.data(), y_ref,
                    M, y_stride, flags.data());
            }

            if (mask != 0) {
                check(stats.x_max_loads_per_active_elem_per_block == 1,
                      "P2-B Stage 1 loads x strictly 1x per active row per block");
            }

            bool pad_ok = true;
            bool rmw_ok = true;
            for (int m = 0; m < M; ++m) {
                bool any_active = false;
                for (int s = 0; s < 3; ++s) {
                    if ((mask & (1 << s)) != 0 && phase_row_active(sb[s].gate, flags.data(), m)) {
                        any_active = true;
                    }
                }
                for (int o = 0; o < y_stride; ++o) {
                    const size_t idx = static_cast<size_t>(m) * y_stride + o;
                    if (!any_active || o >= out_dim) {
                        if (std::memcmp(&y_fused[idx], &y0[idx], sizeof(float)) != 0) pad_ok = false;
                        if (stats.y_rmw_count[idx] != 0) rmw_ok = false;
                    } else {
                        if (stats.y_rmw_count[idx] != 1) rmw_ok = false;
                        max_vs_fp64 = std::max(max_vs_fp64, std::fabs(static_cast<double>(y_fused[idx]) - y_ref[idx]));
                        max_vs_seq = std::max(max_vs_seq, std::fabs(static_cast<double>(y_fused[idx]) - static_cast<double>(y_seq[idx])));
                    }
                }
            }
            check(pad_ok, "P2-B 8-mask sweep leaves gated-off rows and y_stride padding bit-exact");
            check(rmw_ok, "P2-B Stage 2 performs strictly 1x y RMW on active elems and 0x on inactive/padding");
        }
        check(max_vs_fp64 < 1e-3 && max_vs_seq < 1e-5,
              "P2-B 8-mask sweep parity vs FP64 (<1e-3) and sequential (<1e-5)");
        std::printf("[INFO] P2-B 8-mask sweep (64/33/17, All/Think/Answer): vs_fp64=%.3e, vs_seq=%.3e\n",
                    max_vs_fp64, max_vs_seq);

        // Indirect *d_slot2_ptr == nullptr must behave identically to Slot 2 absent
        const CpuSlotDesc* null_t2 = nullptr;
        std::vector<float> y_ind_null = y0;
        std::vector<float> y_no_s2 = y0;
        run_p2b_fused_3slot_cpu_mirror(
            &tbl[0], &tbl[1], &null_t2, 0, x.data(), y_ind_null.data(), M, in_dim, out_dim,
            tmp_stride, y_stride, flags.data(), nullptr, tmp_fused);
        run_p2b_fused_3slot_cpu_mirror(
            &tbl[0], &tbl[1], nullptr, 0, x.data(), y_no_s2.data(), M, in_dim, out_dim,
            tmp_stride, y_stride, flags.data(), nullptr, tmp_fused);
        check(std::memcmp(y_ind_null.data(), y_no_s2.data(), y0.size() * sizeof(float)) == 0,
              "P2-B *d_slot2_ptr==nullptr is bit-exact identical to d_slot2_ptr==nullptr");

        // Slot 0 alpha=0.0 (scale==0.0f) and rank==0 must be bit-exact identical to skipping Slot 0
        CpuSlotDesc tbl0_zero = tbl[0];
        tbl0_zero.scale = 0.0f;
        CpuSlotDesc tbl0_r0 = tbl[0];
        tbl0_r0.rank = 0;
        const CpuSlotDesc* t2_inner = &tbl[2];
        std::vector<float> y_skip0 = y0, y_a0 = y0, y_r0 = y0;
        run_p2b_fused_3slot_cpu_mirror(
            nullptr, &tbl[1], &t2_inner, 0, x.data(), y_skip0.data(), M, in_dim, out_dim,
            tmp_stride, y_stride, flags.data(), nullptr, tmp_fused);
        run_p2b_fused_3slot_cpu_mirror(
            &tbl0_zero, &tbl[1], &t2_inner, 0, x.data(), y_a0.data(), M, in_dim, out_dim,
            tmp_stride, y_stride, flags.data(), nullptr, tmp_fused);
        run_p2b_fused_3slot_cpu_mirror(
            &tbl0_r0, &tbl[1], &t2_inner, 0, x.data(), y_r0.data(), M, in_dim, out_dim,
            tmp_stride, y_stride, flags.data(), nullptr, tmp_fused);
        check(std::memcmp(y_a0.data(), y_skip0.data(), y0.size() * sizeof(float)) == 0,
              "P2-B Slot 0 scale=0.0f bit-exact identical to skipping Slot 0");
        check(std::memcmp(y_r0.data(), y_skip0.data(), y0.size() * sizeof(float)) == 0,
              "P2-B Slot 0 rank=0 bit-exact identical to skipping Slot 0");

        // d_early_stop != 0 skips all Stage-1 & Stage-2 blocks and leaves y bit-exact untouched
        const int32_t stop_on = 1;
        std::vector<float> y_stop = y0;
        run_p2b_fused_3slot_cpu_mirror(
            &tbl[0], &tbl[1], &t2_inner, 0, x.data(), y_stop.data(), M, in_dim, out_dim,
            tmp_stride, y_stride, flags.data(), &stop_on, tmp_fused, &stats);
        bool tmp_all_nan = true;
        for (float v : tmp_fused) if (!std::isnan(v)) tmp_all_nan = false;
        check(std::memcmp(y_stop.data(), y0.data(), y0.size() * sizeof(float)) == 0 &&
              tmp_all_nan && stats.stage1_skipped_early_stop > 0 && stats.stage2_skipped_early_stop > 0,
              "P2-B d_early_stop=1 skips Stage-1/Stage-2 with 0 tmp writes & bit-exact y");
    }

    // 2. Full sweep: M in {1, 2, 7, 8, 9, 17}, R in {16, 32, 64, 70, 520}, y_stride in {0, out_dim+19},
    //    independent mixed phase_gate combinations across all 3 slots vs FP64 ref & sequential.
    {
        const std::vector<int> ms = {1, 2, 7, 8, 9, 17};
        const std::vector<int> rs = {16, 32, 64, 70, 520};
        const uint32_t gate_combos[3][3] = {
            {0u, 1u, 2u},
            {1u, 2u, 1u},
            {2u, 0u, 2u},
        };
        double worst_fp64 = 0.0;
        double worst_seq = 0.0;
        int cases = 0;

        for (int R : rs) {
            const int in_dim = (R >= 520) ? 37 : 67;
            const int out_dim = (R >= 520) ? 73 : 137;
            const float sc_base = 0.35f / std::sqrt(static_cast<float>(R));
            SlotBuf sb[3] = {
                make_slot(R, in_dim, out_dim, sc_base, 0u),
                make_slot(std::max(1, R / 2), in_dim, out_dim, sc_base * 0.9f, 1u),
                make_slot((R == 70) ? 65 : R, in_dim, out_dim, sc_base * 1.1f, 2u),
            };
            for (int M : ms) {
                std::vector<float> x(static_cast<size_t>(M) * in_dim);
                for (float& v : x) v = det_rand(rng, 0.35f);
                std::vector<uint8_t> flags(static_cast<size_t>(M));
                for (int m = 0; m < M; ++m) flags[m] = static_cast<uint8_t>((m + R) % 3);

                for (int ypad : {0, 19}) {
                    const int y_stride = (ypad > 0) ? (out_dim + ypad) : 0;
                    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
                    const auto& gc = gate_combos[(M + R + (ypad > 0 ? 1 : 0)) % 3];

                    CpuSlotDesc tbl[3];
                    for (int s = 0; s < 3; ++s) {
                        tbl[s].a = sb[s].a.data();
                        tbl[s].b_t = sb[s].b_t.data();
                        tbl[s].scale = sb[s].scale;
                        tbl[s].rank = sb[s].rank;
                        tbl[s].in_dim = in_dim;
                        tbl[s].out_dim = out_dim;
                        tbl[s].phase_gate = gc[s];
                    }
                    const CpuSlotDesc* t2_inner = &tbl[2];

                    std::vector<float> y0(static_cast<size_t>(M) * eff_stride);
                    for (float& v : y0) v = det_rand(rng, 0.25f);
                    std::vector<float> y_fused = y0;
                    std::vector<float> y_seq = y0;
                    std::vector<double> y_ref(y0.begin(), y0.end());

                    run_p2b_fused_3slot_cpu_mirror(
                        &tbl[0], &tbl[1], &t2_inner, 0, x.data(), y_fused.data(),
                        M, in_dim, out_dim, R, y_stride, flags.data(), nullptr, tmp_fused, &stats);
                    for (int s = 0; s < 3; ++s) {
                        run_block1_kernel_cpu_mirror(
                            sb[s].a.data(), sb[s].b_t.data(), sb[s].scale, sb[s].rank,
                            in_dim, out_dim, gc[s], x.data(), y_seq.data(),
                            M, R, y_stride, flags.data(), tmp_seq);
                        accumulate_fp64_ref(
                            sb[s].a.data(), sb[s].b_orig.data(), static_cast<double>(sb[s].scale),
                            sb[s].rank, in_dim, out_dim, gc[s], x.data(), y_ref,
                            M, y_stride, flags.data());
                    }

                    bool pad_ok = true;
                    bool finite_ok = true;
                    bool rmw_ok = true;
                    double max_fp64 = 0.0;
                    double max_seq = 0.0;
                    for (int m = 0; m < M; ++m) {
                        const bool any_act =
                            phase_row_active(gc[0], flags.data(), m) ||
                            phase_row_active(gc[1], flags.data(), m) ||
                            phase_row_active(gc[2], flags.data(), m);
                        for (int o = 0; o < eff_stride; ++o) {
                            const size_t idx = static_cast<size_t>(m) * eff_stride + o;
                            if (!std::isfinite(y_fused[idx])) finite_ok = false;
                            if (!any_act || o >= out_dim) {
                                if (std::memcmp(&y_fused[idx], &y0[idx], sizeof(float)) != 0) pad_ok = false;
                                if (stats.y_rmw_count[idx] != 0) rmw_ok = false;
                            } else {
                                if (stats.y_rmw_count[idx] != 1) rmw_ok = false;
                                max_fp64 = std::max(max_fp64, std::fabs(static_cast<double>(y_fused[idx]) - y_ref[idx]));
                                max_seq = std::max(max_seq, std::fabs(static_cast<double>(y_fused[idx]) - static_cast<double>(y_seq[idx])));
                            }
                        }
                    }
                    worst_fp64 = std::max(worst_fp64, max_fp64);
                    worst_seq = std::max(worst_seq, max_seq);
                    check(finite_ok && pad_ok && rmw_ok && max_fp64 < 1e-3 && max_seq < 1e-5,
                          "P2-B M/R/y_stride/mixed-phase sweep vs FP64 & sequential");
                    ++cases;
                }
            }
        }
        std::printf("[INFO] P2-B sweep: %d cases (M in {1,2,7,8,9,17}, R in {16,32,64,70,520}, y_stride), worst_fp64=%.3e, worst_seq=%.3e\n",
                    cases, worst_fp64, worst_seq);
    }
}

} // namespace

int main() {
    test_env_gate();
    test_kernel_sweep();
    test_multislot_and_fallback();
    test_loader_transpose_and_fold_parity();
    test_p2b_fused_env_gate();
    test_p2b_fused_3slot_comprehensive();
    std::printf("[SUMMARY] Block-1 + P2-B CPU tests: %d PASSED, %d FAILED\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
