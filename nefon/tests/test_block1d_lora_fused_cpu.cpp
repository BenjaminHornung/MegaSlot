// Standalone CPU verification for Block-1D LoRA Speed (vec4 Stage 1 + fused ClampedReLU2 Stage 2).
// Compile & run with ASan + UBSan (0% GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -I nefon/include nefon/tests/test_block1d_lora_fused_cpu.cpp
//       -o /tmp/test_block1d_lora_fused_cpu
//   /tmp/test_block1d_lora_fused_cpu

#define NEFON_RUNTIME_LORA_CPU_ONLY 1
#include "nemochonk_lora.hpp"
#include "nemochonk_runtime_lora.cuh"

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

uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

float bits_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_bits(float f) noexcept {
    uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_bits_to_f32(uint16_t b) noexcept {
    return bits_f32(static_cast<uint32_t>(b) << 16);
}

struct Uint2Sim {
    uint32_t x;
    uint32_t y;
};

struct Float4Sim {
    float x;
    float y;
    float z;
    float w;
};

// Exact mirror of bf16x4_uint2_to_float4 in nemochonk_runtime_lora.cu.
Float4Sim bf16x4_uint2_to_float4_sim(Uint2Sim u) noexcept {
    Float4Sim out;
    out.x = bits_f32((u.x & 0xFFFFu) << 16);
    out.y = bits_f32(u.x & 0xFFFF0000u);
    out.z = bits_f32((u.y & 0xFFFFu) << 16);
    out.w = bits_f32(u.y & 0xFFFF0000u);
    return out;
}

// Verbatim mirror of nemochonk_clamped_relu2 in nefon/include/nemochonk_quant.cuh:152-164.
float exact_nemochonk_clamped_relu2_ref(float v, float clamp_scale) noexcept {
    if (v <= 0.0f) {
        return 0.0f;
    }
    if (clamp_scale > 0.0f) {
        const float t = clamp_scale * std::tanh(v / clamp_scale);
        return t * t;
    }
    return v * v;
}

float det_rand(uint64_t& state, float amp) noexcept {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t u = static_cast<uint32_t>(state >> 40);
    const float t = static_cast<float>(u) / static_cast<float>(1u << 24);
    return (2.0f * t - 1.0f) * amp;
}

bool approx_eq(float a, float b, float abs_tol, float rel_tol) noexcept {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (std::isinf(a) && std::isinf(b)) return (std::signbit(a) == std::signbit(b));
    const float diff = std::fabs(a - b);
    const float scale = std::max(std::fabs(a), std::fabs(b));
    return diff <= std::max(abs_tol, rel_tol * scale);
}

void set_env_raw(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void unset_env_raw(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

void test_env_precedence() {
    using namespace hf::nemochonk;

    // Clear all relevant env vars first.
    hf::env::unset("NEFON_LORA_FUSED_CLAMPED_RELU2");
    hf::env::unset("NEFON_LORA_VEC4");
    hf::env::unset("NEFON_LORA_FUSED_MULTISLOT");

    // Defaults must all be true.
    check(parse_lora_fused_clamped_relu2_env() == true, "env: fused_clamped_relu2 default true");
    check(parse_lora_vec4_env() == true, "env: lora_vec4 default true");
    check(parse_lora_fused_multislot_env() == true, "env: fused_multislot default true");

    // Cached getters default to true before any mutation.
    check(lora_fused_clamped_relu2_enabled() == true, "env: cached fused_clamped_relu2 default true");
    check(lora_vec4_enabled() == true, "env: cached lora_vec4 default true");

    const char* falsy[] = {"0", "false", "FALSE", "False", "off", "OFF", "no", "NO"};
    const char* truthy[] = {"1", "true", "TRUE", "yes", "on", ""};

    for (const char* v : falsy) {
        set_env_raw("NEFON_LORA_FUSED_CLAMPED_RELU2", v);
        check(!parse_lora_fused_clamped_relu2_env(), "env: NEFON fused_clamped_relu2 falsy");
        set_env_raw("NEFON_LORA_VEC4", v);
        check(!parse_lora_vec4_env(), "env: NEFON lora_vec4 falsy");
    }
    for (const char* v : truthy) {
        set_env_raw("NEFON_LORA_FUSED_CLAMPED_RELU2", v);
        check(parse_lora_fused_clamped_relu2_env(), "env: NEFON fused_clamped_relu2 truthy");
        set_env_raw("NEFON_LORA_VEC4", v);
        check(parse_lora_vec4_env(), "env: NEFON lora_vec4 truthy");
    }

    // Precedence: MEGASLOT_* MUST win over NEFON_* in both directions.
    set_env_raw("NEFON_LORA_FUSED_CLAMPED_RELU2", "1");
    set_env_raw("MEGASLOT_LORA_FUSED_CLAMPED_RELU2", "0");
    check(!parse_lora_fused_clamped_relu2_env(), "env: MEGASLOT=0 overrides NEFON=1 (clamped_relu2)");

    set_env_raw("NEFON_LORA_FUSED_CLAMPED_RELU2", "0");
    set_env_raw("MEGASLOT_LORA_FUSED_CLAMPED_RELU2", "1");
    check(parse_lora_fused_clamped_relu2_env(), "env: MEGASLOT=1 overrides NEFON=0 (clamped_relu2)");

    unset_env_raw("MEGASLOT_LORA_FUSED_CLAMPED_RELU2");
    check(!parse_lora_fused_clamped_relu2_env(), "env: falls back to NEFON=0 when MEGASLOT unset (clamped_relu2)");

    set_env_raw("NEFON_LORA_VEC4", "1");
    set_env_raw("MEGASLOT_LORA_VEC4", "false");
    check(!parse_lora_vec4_env(), "env: MEGASLOT=false overrides NEFON=1 (vec4)");

    set_env_raw("NEFON_LORA_VEC4", "off");
    set_env_raw("MEGASLOT_LORA_VEC4", "1");
    check(parse_lora_vec4_env(), "env: MEGASLOT=1 overrides NEFON=off (vec4)");

    unset_env_raw("MEGASLOT_LORA_VEC4");
    check(!parse_lora_vec4_env(), "env: falls back to NEFON=off when MEGASLOT unset (vec4)");

    // Cached getters remain immutable after process-wide initialization.
    check(lora_fused_clamped_relu2_enabled() == true, "env: cached fused_clamped_relu2 remains immutable");
    check(lora_vec4_enabled() == true, "env: cached lora_vec4 remains immutable");

    hf::env::unset("NEFON_LORA_FUSED_CLAMPED_RELU2");
    hf::env::unset("NEFON_LORA_VEC4");
    hf::env::unset("NEFON_LORA_FUSED_MULTISLOT");
}

void test_clamped_relu2_parity() {
    using namespace hf::nemochonk;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    const std::array<float, 8> scales = {0.0f, -0.0f, -1.0f, -10.0f, 0.5f, 1.0f, 10.0f, qnan};
    const std::array<float, 20> values = {
        -inf, -1e6f, -100.0f, -10.0f, -1e-6f, -0.0f, 0.0f, 1e-7f, 1e-3f,
        0.05f, 0.25f, 1.0f, 2.5f, 10.0f, 25.0f, 100.0f, 1000.0f, 1e6f, inf, qnan
    };

    for (float sc : scales) {
        for (float v : values) {
            const float got = lora_clamped_relu2_scalar(v, sc);
            const float ref = exact_nemochonk_clamped_relu2_ref(v, sc);
            if (std::isnan(ref)) {
                check(std::isnan(got), "clamped_relu2: NaN parity");
            } else {
                check(f32_bits(got) == f32_bits(ref), "clamped_relu2: bit-exact parity vs nemochonk_clamped_relu2");
            }
        }
    }

    // Explicit edge checks.
    check(f32_bits(lora_clamped_relu2_scalar(-5.0f, 10.0f)) == 0u, "clamped_relu2: negative -> +0.0f");
    check(f32_bits(lora_clamped_relu2_scalar(-0.0f, 10.0f)) == 0u, "clamped_relu2: -0.0f -> +0.0f");
    check(f32_bits(lora_clamped_relu2_scalar(0.0f, 10.0f)) == 0u, "clamped_relu2: +0.0f -> +0.0f");
    check(f32_bits(lora_clamped_relu2_scalar(-inf, 10.0f)) == 0u, "clamped_relu2: -inf -> +0.0f");
    check(f32_bits(lora_clamped_relu2_scalar(1000.0f, 10.0f)) == f32_bits(100.0f),
          "clamped_relu2: large positive saturates to clamp_scale^2");
    check(f32_bits(lora_clamped_relu2_scalar(inf, 10.0f)) == f32_bits(100.0f),
          "clamped_relu2: +inf saturates to clamp_scale^2");
    check(f32_bits(lora_clamped_relu2_scalar(3.0f, 0.0f)) == f32_bits(9.0f),
          "clamped_relu2: clamp_scale==0 -> plain relu2");
    check(f32_bits(lora_clamped_relu2_scalar(4.0f, -2.0f)) == f32_bits(16.0f),
          "clamped_relu2: clamp_scale<0 -> plain relu2");
    check(std::isinf(lora_clamped_relu2_scalar(inf, 0.0f)) && !std::signbit(lora_clamped_relu2_scalar(inf, 0.0f)),
          "clamped_relu2: +inf with clamp_scale==0 -> +inf");
    check(approx_eq(lora_clamped_relu2_scalar(1e-3f, 10.0f), 1e-6f, 1e-12f, 1e-4f),
          "clamped_relu2: small positive ~ v^2");
}

struct OwnedLoRA {
    std::vector<float> a;     // [rank, in_dim]
    std::vector<float> b;     // [out_dim, rank]
    std::vector<uint16_t> a_bf16;
    std::vector<uint16_t> b_t_bf16; // [rank, out_dim]
    float scale = 1.0f;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    uint32_t phase_gate = 0u;

    hf::nemochonk::LoRACpuRefMatrix as_ref() const {
        return {a.data(), b.data(), scale, rank, in_dim, out_dim};
    }
};

OwnedLoRA make_random_lora(uint64_t& rng, int rank, int in_dim, int out_dim, float scale, uint32_t gate) {
    OwnedLoRA m;
    m.rank = rank;
    m.in_dim = in_dim;
    m.out_dim = out_dim;
    m.scale = scale;
    m.phase_gate = gate;
    m.a.resize(static_cast<size_t>(rank) * static_cast<size_t>(in_dim));
    m.b.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(rank));
    m.a_bf16.resize(m.a.size());
    m.b_t_bf16.resize(static_cast<size_t>(rank) * static_cast<size_t>(out_dim));

    for (size_t i = 0; i < m.a.size(); ++i) {
        const float v = det_rand(rng, 0.25f);
        m.a_bf16[i] = f32_to_bf16_bits(v);
        m.a[i] = bf16_bits_to_f32(m.a_bf16[i]); // exact BF16-rounded value for kernel parity
    }
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            const float v = det_rand(rng, 0.25f);
            const uint16_t bv = f32_to_bf16_bits(v);
            m.b[static_cast<size_t>(o) * static_cast<size_t>(rank) + static_cast<size_t>(r)] = bf16_bits_to_f32(bv);
            m.b_t_bf16[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] = bv;
        }
    }
    return m;
}

// Exact CPU mirror of our Block-1D GPU kernels:
//   - Stage 1: float4 x + uint2 (4x BF16 A) when aligned & in_dim%4==0, else scalar; Wave32 shuffle
//   - Stage 2: templated BlockThreads (32 for out_dim<=1024 decode, 64 otherwise), FuseClampedRelu2=true
//              NEVER early-returns on union_mask == 0; leaves y_stride padding untouched.
void run_block1d_fused_gpu_mirror(
    const OwnedLoRA* s0,
    float alpha0,
    const OwnedLoRA* s1,
    const OwnedLoRA* s2,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float clamp_scale,
    int tmp_stride,
    int y_stride,
    const uint8_t* flags,
    bool force_vec4)
{
    using namespace hf::nemochonk;
    constexpr int kWarpWidth = 32;
    constexpr int kStage2MTile = 8;

    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    const OwnedLoRA* slots[3] = {s0, s1, s2};
    const float eff_scales[3] = {
        s0 ? (s0->scale * clamp_slot0_alpha(alpha0)) : 0.0f,
        s1 ? s1->scale : 0.0f,
        s2 ? s2->scale : 0.0f
    };

    std::vector<float> d_tmp(static_cast<size_t>(3) * static_cast<size_t>(M) * static_cast<size_t>(tmp_stride),
                             std::numeric_limits<float>::quiet_NaN());
    const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(tmp_stride);

    // Stage 1 mirror (MTile=1 for M==1, MTile=8 otherwise; BlockThreads=256 if MTile==1 && in_dim>=2048 else 128)
    const int m_tile = (M == 1) ? 1 : 8;
    const int threads1 = (m_tile == 1 && in_dim >= 2048) ? 256 : 128;
    const int num_warps1 = threads1 / kWarpWidth;
    const int m_blocks1 = (M + m_tile - 1) / m_tile;

    for (int bx = 0; bx < m_blocks1; ++bx) {
        const int m0 = bx * m_tile;
        const int m_cnt = std::min(m_tile, M - m0);
        for (int r0 = 0; r0 < tmp_stride; ++r0) {
            uint32_t active_mask[3] = {0u, 0u, 0u};
            uint32_t union_mask = 0u;
            const uint16_t* a_row[3] = {nullptr, nullptr, nullptr};
            for (int s = 0; s < 3; ++s) {
                if (slots[s] && slots[s]->rank > r0 && eff_scales[s] != 0.0f &&
                    slots[s]->in_dim == in_dim && !slots[s]->a_bf16.empty() && !slots[s]->b_t_bf16.empty()) {
                    uint32_t mk = 0u;
                    for (int ml = 0; ml < m_tile; ++ml) {
                        if (ml < m_cnt && lora_cpu_phase_row_active(slots[s]->phase_gate, flags, m0 + ml)) {
                            mk |= (1u << ml);
                        }
                    }
                    if (mk != 0u) {
                        a_row[s] = slots[s]->a_bf16.data() + static_cast<size_t>(r0) * static_cast<size_t>(in_dim);
                        active_mask[s] = mk;
                        union_mask |= mk;
                    }
                }
            }
            if (union_mask == 0u) continue;

            const float* x_base = x + static_cast<size_t>(m0) * static_cast<size_t>(in_dim);
            const bool use_vec4 = force_vec4 && lora_vec4_eligible(in_dim, x_base, a_row[0], a_row[1], a_row[2]);

            std::vector<float> sh_red(static_cast<size_t>(3 * m_tile * num_warps1), 0.0f);
            for (int w = 0; w < num_warps1; ++w) {
                float lane_acc[3][8][32];
                std::memset(lane_acc, 0, sizeof(lane_acc));
                for (int lane = 0; lane < kWarpWidth; ++lane) {
                    const int tid = w * kWarpWidth + lane;
                    if (use_vec4) {
                        const int in_dim4 = in_dim >> 2;
                        for (int i4 = tid; i4 < in_dim4; i4 += threads1) {
                            Float4Sim av[3] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
                            for (int s = 0; s < 3; ++s) {
                                if (a_row[s] != nullptr) {
                                    Uint2Sim u;
                                    std::memcpy(&u, a_row[s] + static_cast<size_t>(i4) * 4, sizeof(u));
                                    av[s] = bf16x4_uint2_to_float4_sim(u);
                                }
                            }
                            for (int ml = 0; ml < m_tile; ++ml) {
                                if (m_tile == 1 || (union_mask & (1u << ml)) != 0u) {
                                    const float* xp = x_base + static_cast<size_t>(ml) * static_cast<size_t>(in_dim)
                                                             + static_cast<size_t>(i4) * 4;
                                    for (int s = 0; s < 3; ++s) {
                                        if ((active_mask[s] & (1u << ml)) != 0u) {
                                            lane_acc[s][ml][lane] += av[s].x * xp[0] + av[s].y * xp[1] +
                                                                     av[s].z * xp[2] + av[s].w * xp[3];
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for (int i = tid; i < in_dim; i += threads1) {
                            float av[3] = {0, 0, 0};
                            for (int s = 0; s < 3; ++s) {
                                av[s] = a_row[s] ? bf16_bits_to_f32(a_row[s][i]) : 0.0f;
                            }
                            for (int ml = 0; ml < m_tile; ++ml) {
                                if (m_tile == 1 || (union_mask & (1u << ml)) != 0u) {
                                    const float xv = x_base[static_cast<size_t>(ml) * static_cast<size_t>(in_dim) + static_cast<size_t>(i)];
                                    for (int s = 0; s < 3; ++s) {
                                        if ((active_mask[s] & (1u << ml)) != 0u) {
                                            lane_acc[s][ml][lane] += av[s] * xv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for (int s = 0; s < 3; ++s) {
                    if (active_mask[s] == 0u) continue;
                    for (int ml = 0; ml < m_tile; ++ml) {
                        if ((active_mask[s] & (1u << ml)) == 0u) continue;
                        for (int off = kWarpWidth >> 1; off > 0; off >>= 1) {
                            for (int lane = 0; lane < off; ++lane) {
                                lane_acc[s][ml][lane] += lane_acc[s][ml][lane + off];
                            }
                        }
                        sh_red[static_cast<size_t>((s * m_tile + ml) * num_warps1 + w)] = lane_acc[s][ml][0];
                    }
                }
            }
            for (int s = 0; s < 3; ++s) {
                if (active_mask[s] == 0u) continue;
                float* t_s = d_tmp.data() + static_cast<size_t>(s) * plane;
                for (int ml = 0; ml < m_tile; ++ml) {
                    if ((active_mask[s] & (1u << ml)) == 0u) continue;
                    float sum = 0.0f;
                    for (int w = 0; w < num_warps1; ++w) {
                        sum += sh_red[static_cast<size_t>((s * m_tile + ml) * num_warps1 + w)];
                    }
                    t_s[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r0)] =
                        eff_scales[s] * sum;
                }
            }
        }
    }

    // Stage 2 mirror (BlockThreads=32 for M<=8 && out_dim<=1024, 64 for M<=8 && out_dim>1024, 128 for M>8)
    const int threads2 = (M <= kStage2MTile) ? ((out_dim <= 1024) ? 32 : 64) : 128;
    const int o_blocks2 = (out_dim + threads2 - 1) / threads2;
    const int m_blocks2 = (M + kStage2MTile - 1) / kStage2MTile;
    for (int by = 0; by < m_blocks2; ++by) {
        const int m0 = by * kStage2MTile;
        const int m_cnt = std::min(kStage2MTile, M - m0);
        uint32_t active_mask[3] = {0u, 0u, 0u};
        uint32_t union_mask = 0u;
        for (int s = 0; s < 3; ++s) {
            if (slots[s] && slots[s]->rank > 0 && eff_scales[s] != 0.0f &&
                slots[s]->out_dim == out_dim && !slots[s]->a_bf16.empty() && !slots[s]->b_t_bf16.empty()) {
                uint32_t mk = 0u;
                for (int ml = 0; ml < kStage2MTile; ++ml) {
                    if (ml < m_cnt && lora_cpu_phase_row_active(slots[s]->phase_gate, flags, m0 + ml)) {
                        mk |= (1u << ml);
                    }
                }
                if (mk != 0u) {
                    active_mask[s] = mk;
                    union_mask |= mk;
                }
            }
        }
        for (int bx = 0; bx < o_blocks2; ++bx) {
            for (int tid = 0; tid < threads2; ++tid) {
                const int o = bx * threads2 + tid;
                if (o >= out_dim) continue;
                float acc[kStage2MTile] = {};
                if (union_mask != 0u) {
                    for (int s = 0; s < 3; ++s) {
                        if (active_mask[s] == 0u) continue;
                        const float* t_s = d_tmp.data() + static_cast<size_t>(s) * plane;
                        for (int r = 0; r < slots[s]->rank; ++r) {
                            const float bv = bf16_bits_to_f32(
                                slots[s]->b_t_bf16[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)]);
                            for (int ml = 0; ml < kStage2MTile; ++ml) {
                                if ((active_mask[s] & (1u << ml)) != 0u) {
                                    acc[ml] += bv * t_s[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)];
                                }
                            }
                        }
                    }
                }
                for (int ml = 0; ml < m_cnt; ++ml) {
                    float& dst = y[static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)];
                    const float v = ((union_mask & (1u << ml)) != 0u) ? (dst + acc[ml]) : dst;
                    dst = lora_clamped_relu2_scalar(v, clamp_scale);
                }
            }
        }
    }
}

void test_all_8_slot_combinations() {
    using namespace hf::nemochonk;
    uint64_t rng = 0x123456789ABCDEFULL;
    constexpr int in_dim = 64;
    constexpr int out_dim = 48;
    constexpr int tmp_stride = 16;

    const OwnedLoRA l0 = make_random_lora(rng, 12, in_dim, out_dim, 0.5f, 0u);
    const OwnedLoRA l1 = make_random_lora(rng, 8, in_dim, out_dim, 0.35f, 0u);
    const OwnedLoRA l2 = make_random_lora(rng, 16, in_dim, out_dim, 0.25f, 0u);

    const std::array<int, 4> m_cases = {1, 7, 9, 17};
    const std::array<float, 2> scale_cases = {10.0f, 0.0f};

    for (int M : m_cases) {
        alignas(16) std::vector<float> x(static_cast<size_t>(M) * in_dim);
        for (float& xv : x) xv = det_rand(rng, 1.5f);
        std::vector<float> y_init(static_cast<size_t>(M) * out_dim);
        for (float& yv : y_init) yv = det_rand(rng, 2.0f);

        for (float clamp_scale : scale_cases) {
            for (int mask = 0; mask < 8; ++mask) {
                const OwnedLoRA* s0 = (mask & 1) ? &l0 : nullptr;
                const OwnedLoRA* s1 = (mask & 2) ? &l1 : nullptr;
                const OwnedLoRA* s2 = (mask & 4) ? &l2 : nullptr;
                const LoRACpuRefMatrix r0 = l0.as_ref();
                const LoRACpuRefMatrix r1 = l1.as_ref();
                const LoRACpuRefMatrix r2 = l2.as_ref();

                // Reference: sequential apply_3slot_lora_cpu_ref + exact_nemochonk_clamped_relu2_ref
                std::vector<float> y_seq = y_init;
                apply_3slot_lora_cpu_ref(
                    s0 ? &r0 : nullptr, 0.85f,
                    s1 ? &r1 : nullptr,
                    s2 ? &r2 : nullptr,
                    x.data(), y_seq.data(), M, 0);
                for (float& yv : y_seq) {
                    yv = exact_nemochonk_clamped_relu2_ref(yv, clamp_scale);
                }

                // Under test: apply_3slot_lora_clamped_relu2_cpu_ref
                std::vector<float> y_fused = y_init;
                apply_3slot_lora_clamped_relu2_cpu_ref(
                    s0 ? &r0 : nullptr, 0.85f,
                    s1 ? &r1 : nullptr,
                    s2 ? &r2 : nullptr,
                    x.data(), y_fused.data(), M, out_dim, clamp_scale, 0);

                // Under test: vec4 GPU mirror
                std::vector<float> y_vec4 = y_init;
                run_block1d_fused_gpu_mirror(
                    s0, 0.85f, s1, s2, x.data(), y_vec4.data(),
                    M, in_dim, out_dim, clamp_scale, tmp_stride, 0, nullptr, true);

                // Under test: scalar GPU mirror
                std::vector<float> y_scalar = y_init;
                run_block1d_fused_gpu_mirror(
                    s0, 0.85f, s1, s2, x.data(), y_scalar.data(),
                    M, in_dim, out_dim, clamp_scale, tmp_stride, 0, nullptr, false);

                bool ok_fused = true;
                bool ok_vec4 = true;
                bool ok_scalar = true;
                for (size_t i = 0; i < y_seq.size(); ++i) {
                    if (!approx_eq(y_fused[i], y_seq[i], 1e-5f, 1e-5f)) ok_fused = false;
                    if (!approx_eq(y_vec4[i], y_seq[i], 1e-5f, 1e-5f)) ok_vec4 = false;
                    if (!approx_eq(y_scalar[i], y_seq[i], 1e-5f, 1e-5f)) ok_scalar = false;
                }
                check(ok_fused, "8-combo: apply_3slot_lora_clamped_relu2_cpu_ref matches sequential ref");
                check(ok_vec4, "8-combo: vec4 GPU mirror matches sequential ref");
                check(ok_scalar, "8-combo: scalar GPU mirror matches sequential ref");
            }
        }
    }

    // Special alpha0=0 / clamp / NaN / rank=0 checks: ClampedReLU2 MUST STILL run!
    alignas(16) std::vector<float> x(in_dim, 1.0f);
    std::vector<float> y_base = {-3.0f, -0.0f, 0.0f, 0.5f, 2.0f, 100.0f};
    std::vector<float> y_expect = y_base;
    for (float& v : y_expect) v = exact_nemochonk_clamped_relu2_ref(v, 5.0f);

    LoRACpuRefMatrix r0 = l0.as_ref();
    r0.out_dim = 6;
    LoRACpuRefMatrix r_zero = r0;
    r_zero.rank = 0;
    for (float a0 : {0.0f, -0.5f, std::numeric_limits<float>::quiet_NaN()}) {
        std::vector<float> y_got = y_base;
        apply_3slot_lora_clamped_relu2_cpu_ref(&r0, a0, nullptr, nullptr, x.data(), y_got.data(), 1, 6, 5.0f);
        bool ok = true;
        for (size_t i = 0; i < y_got.size(); ++i) ok = ok && (f32_bits(y_got[i]) == f32_bits(y_expect[i]));
        check(ok, "alpha0<=0/NaN: ClampedReLU2 still runs bit-exactly with zero LoRA delta");
    }
    {
        std::vector<float> y_got = y_base;
        apply_3slot_lora_clamped_relu2_cpu_ref(&r_zero, 1.0f, nullptr, nullptr, x.data(), y_got.data(), 1, 6, 5.0f);
        bool ok = true;
        for (size_t i = 0; i < y_got.size(); ++i) ok = ok && (f32_bits(y_got[i]) == f32_bits(y_expect[i]));
        check(ok, "rank==0: ClampedReLU2 still runs bit-exactly");
    }
    {
        std::vector<float> y_got = y_base;
        apply_3slot_lora_clamped_relu2_cpu_ref(nullptr, 1.0f, nullptr, nullptr, nullptr, y_got.data(), 1, 6, 5.0f);
        bool ok = true;
        for (size_t i = 0; i < y_got.size(); ++i) ok = ok && (f32_bits(y_got[i]) == f32_bits(y_expect[i]));
        check(ok, "all-null slots + null x: ClampedReLU2 still runs bit-exactly");
    }
    // alpha0 > 1.15 clamps to 1.15
    {
        OwnedLoRA l0_s = make_random_lora(rng, 4, 16, 6, 0.5f, 0u);
        alignas(16) std::vector<float> xs(16, 0.5f);
        LoRACpuRefMatrix rs = l0_s.as_ref();
        std::vector<float> y_a = y_base, y_b = y_base;
        apply_3slot_lora_clamped_relu2_cpu_ref(&rs, 1.15f, nullptr, nullptr, xs.data(), y_a.data(), 1, 6, 5.0f);
        apply_3slot_lora_clamped_relu2_cpu_ref(&rs, 2.50f, nullptr, nullptr, xs.data(), y_b.data(), 1, 6, 5.0f);
        bool ok = true;
        for (size_t i = 0; i < y_a.size(); ++i) ok = ok && (f32_bits(y_a[i]) == f32_bits(y_b[i]));
        check(ok, "alpha0 > 1.15 clamped identically to 1.15");
    }
}

void test_phase_gating_and_ystride_padding() {
    using namespace hf::nemochonk;
    uint64_t rng = 0xFEEDFACECAFEBEEFULL;
    constexpr int M = 11;
    constexpr int in_dim = 32;
    constexpr int out_dim = 37;   // non-multiple of 32
    constexpr int y_stride = 53;  // padding columns [37..52]
    constexpr int tmp_stride = 8;
    constexpr float clamp_scale = 8.0f;

    // Slot 0: ThinkOnly (1), Slot 1: AnswerOnly (2), Slot 2: ThinkOnly (1).
    // Prompt rows (0) have ALL slots gated off — ClampedReLU2 MUST STILL execute on them!
    const OwnedLoRA l0 = make_random_lora(rng, 6, in_dim, out_dim, 0.4f, 1u);
    const OwnedLoRA l1 = make_random_lora(rng, 5, in_dim, out_dim, 0.5f, 2u);
    const OwnedLoRA l2 = make_random_lora(rng, 8, in_dim, out_dim, 0.3f, 1u);
    const LoRACpuRefMatrix r0 = l0.as_ref();
    const LoRACpuRefMatrix r1 = l1.as_ref();
    const LoRACpuRefMatrix r2 = l2.as_ref();

    // Mix of Prompt (0), Think (1), Answer (2), including an entire tile [8..10] all Prompt!
    const std::array<uint8_t, M> flags = {0, 1, 2, 0, 1, 2, 0, 1, 0, 0, 0};
    alignas(16) std::vector<float> x(static_cast<size_t>(M) * in_dim);
    for (float& xv : x) xv = det_rand(rng, 1.25f);

    std::vector<float> y_init(static_cast<size_t>(M) * y_stride);
    const std::array<uint32_t, 4> sentinels = {
        f32_bits(-99.5f), f32_bits(12345.0f), f32_bits(-std::numeric_limits<float>::infinity()), 0x7FC01234u
    };
    for (int m = 0; m < M; ++m) {
        for (int o = 0; o < out_dim; ++o) {
            y_init[static_cast<size_t>(m) * y_stride + static_cast<size_t>(o)] = det_rand(rng, 3.0f);
        }
        for (int o = out_dim; o < y_stride; ++o) {
            y_init[static_cast<size_t>(m) * y_stride + static_cast<size_t>(o)] =
                bits_f32(sentinels[static_cast<size_t>(m + o) % sentinels.size()]);
        }
    }

    // Manual ground truth.
    std::vector<float> y_ref = y_init;
    for (int m = 0; m < M; ++m) {
        std::vector<float> delta(out_dim, 0.0f);
        const float* xr = x.data() + static_cast<size_t>(m) * in_dim;
        auto add_slot = [&](const OwnedLoRA& s, float mult) {
            if (!lora_cpu_phase_row_active(s.phase_gate, flags.data(), m)) return;
            std::vector<float> h(static_cast<size_t>(s.rank), 0.0f);
            for (int r = 0; r < s.rank; ++r) {
                float acc = 0.0f;
                for (int i = 0; i < in_dim; ++i) acc += s.a[static_cast<size_t>(r) * in_dim + i] * xr[i];
                h[static_cast<size_t>(r)] = s.scale * mult * acc;
            }
            for (int o = 0; o < out_dim; ++o) {
                float acc = 0.0f;
                for (int r = 0; r < s.rank; ++r) acc += s.b[static_cast<size_t>(o) * s.rank + r] * h[static_cast<size_t>(r)];
                delta[static_cast<size_t>(o)] += acc;
            }
        };
        add_slot(l0, 0.9f);
        add_slot(l1, 1.0f);
        add_slot(l2, 1.0f);
        for (int o = 0; o < out_dim; ++o) {
            float& dst = y_ref[static_cast<size_t>(m) * y_stride + static_cast<size_t>(o)];
            dst = exact_nemochonk_clamped_relu2_ref(dst + delta[static_cast<size_t>(o)], clamp_scale);
        }
    }

    // 1. CPU ref helper with mixed phases + y_stride.
    std::vector<float> y_cpu = y_init;
    apply_3slot_lora_clamped_relu2_cpu_ref(
        &r0, 0.9f, &r1, &r2, x.data(), y_cpu.data(), M, out_dim, clamp_scale, y_stride,
        flags.data(), l0.phase_gate, l1.phase_gate, l2.phase_gate);

    // 2. GPU mirror with mixed phases (includes tile [8..10] where union_mask == 0!) + y_stride.
    std::vector<float> y_gpu = y_init;
    run_block1d_fused_gpu_mirror(
        &l0, 0.9f, &l1, &l2, x.data(), y_gpu.data(), M, in_dim, out_dim, clamp_scale,
        tmp_stride, y_stride, flags.data(), true);

    // 3. All-prompt rows (every single slot gated off globally).
    std::array<uint8_t, M> all_prompt{};
    std::vector<float> y_all_gated_cpu = y_init;
    std::vector<float> y_all_gated_gpu = y_init;
    apply_3slot_lora_clamped_relu2_cpu_ref(
        &r0, 0.9f, &r1, &r2, x.data(), y_all_gated_cpu.data(), M, out_dim, clamp_scale, y_stride,
        all_prompt.data(), l0.phase_gate, l1.phase_gate, l2.phase_gate);
    run_block1d_fused_gpu_mirror(
        &l0, 0.9f, &l1, &l2, x.data(), y_all_gated_gpu.data(), M, in_dim, out_dim, clamp_scale,
        tmp_stride, y_stride, all_prompt.data(), true);

    bool ok_cpu_data = true, ok_cpu_pad = true;
    bool ok_gpu_data = true, ok_gpu_pad = true;
    bool ok_gated_cpu = true, ok_gated_gpu = true, ok_gated_pad = true;
    for (int m = 0; m < M; ++m) {
        for (int o = 0; o < out_dim; ++o) {
            const size_t idx = static_cast<size_t>(m) * y_stride + static_cast<size_t>(o);
            if (!approx_eq(y_cpu[idx], y_ref[idx], 1e-5f, 1e-5f)) ok_cpu_data = false;
            if (!approx_eq(y_gpu[idx], y_ref[idx], 1e-5f, 1e-5f)) ok_gpu_data = false;
            const float only_act = exact_nemochonk_clamped_relu2_ref(y_init[idx], clamp_scale);
            if (f32_bits(y_all_gated_cpu[idx]) != f32_bits(only_act)) ok_gated_cpu = false;
            if (f32_bits(y_all_gated_gpu[idx]) != f32_bits(only_act)) ok_gated_gpu = false;
        }
        for (int o = out_dim; o < y_stride; ++o) {
            const size_t idx = static_cast<size_t>(m) * y_stride + static_cast<size_t>(o);
            const uint32_t orig_bits = f32_bits(y_init[idx]);
            if (f32_bits(y_cpu[idx]) != orig_bits) ok_cpu_pad = false;
            if (f32_bits(y_gpu[idx]) != orig_bits) ok_gpu_pad = false;
            if (f32_bits(y_all_gated_cpu[idx]) != orig_bits || f32_bits(y_all_gated_gpu[idx]) != orig_bits) {
                ok_gated_pad = false;
            }
        }
    }
    check(ok_cpu_data, "phase-gate + y_stride: cpu_ref active/gated rows match ground truth");
    check(ok_cpu_pad, "phase-gate + y_stride: cpu_ref leaves padding bit-exact untouched");
    check(ok_gpu_data, "phase-gate + y_stride: gpu_mirror active/gated/union_mask=0 rows match ground truth");
    check(ok_gpu_pad, "phase-gate + y_stride: gpu_mirror leaves padding bit-exact untouched");
    check(ok_gated_cpu, "all-gated-off: cpu_ref still applies exact ClampedReLU2");
    check(ok_gated_gpu, "all-gated-off: gpu_mirror still applies exact ClampedReLU2");
    check(ok_gated_pad, "all-gated-off: y_stride padding remains bit-exact untouched");
}

void test_vec4_alignment_and_unpack() {
    using namespace hf::nemochonk;
    alignas(16) uint8_t x_buf[128] = {};
    alignas(16) uint8_t a0_buf[64] = {};
    alignas(16) uint8_t a1_buf[64] = {};
    alignas(16) uint8_t a2_buf[64] = {};

    const float* x_al = reinterpret_cast<const float*>(x_buf);
    const void* a0_al = a0_buf;
    const void* a1_al = a1_buf;
    const void* a2_al = a2_buf;

    check(lora_vec4_eligible(64, x_al, a0_al, a1_al, a2_al), "vec4: aligned pointers & in_dim%4==0 eligible");
    check(lora_vec4_eligible(4, x_al, a0_al, nullptr, nullptr), "vec4: nullptr unused slots allowed");
    check(lora_vec4_eligible(3072, x_al, a0_al, a1_al, a2_al), "vec4: in_dim=3072 eligible");
    check(lora_vec4_eligible(768, x_al, a0_al, nullptr, a2_al), "vec4: in_dim=768 eligible");

    // Bad in_dim
    for (int bad_dim : {0, -4, 1, 2, 3, 7, 770}) {
        check(!lora_vec4_eligible(bad_dim, x_al, a0_al, a1_al, a2_al), "vec4: rejects non-multiple-of-4 or <=0 in_dim");
    }
    // Null x
    check(!lora_vec4_eligible(64, nullptr, a0_al, a1_al, a2_al), "vec4: rejects nullptr x");
    // Unaligned x (not 16B)
    for (size_t off : {4u, 8u, 12u}) {
        check(!lora_vec4_eligible(64, reinterpret_cast<const float*>(x_buf + off), a0_al, a1_al, a2_al),
              "vec4: rejects x not 16B aligned");
    }
    // Unaligned a0, a1, a2 (not 8B)
    for (size_t off : {2u, 4u, 6u}) {
        check(!lora_vec4_eligible(64, x_al, a0_buf + off, a1_al, a2_al), "vec4: rejects unaligned a0");
        check(!lora_vec4_eligible(64, x_al, a0_al, a1_buf + off, a2_al), "vec4: rejects unaligned a1");
        check(!lora_vec4_eligible(64, x_al, a0_al, a1_al, a2_buf + off), "vec4: rejects unaligned a2");
    }

    // Verify bf16x4_uint2_to_float4 bit-exact unpacking (little-endian order).
    const std::array<uint16_t, 8> bf_vals = {
        0x0000u, // +0.0f
        0x8000u, // -0.0f
        0x3F80u, // 1.0f
        0xBF80u, // -1.0f
        0x7F80u, // +Inf
        0xFF80u, // -Inf
        0x0001u, // smallest subnormal
        0x7FC0u  // qNaN
    };
    for (size_t base = 0; base < bf_vals.size(); base += 4) {
        Uint2Sim u;
        std::memcpy(&u, &bf_vals[base], sizeof(u));
        const Float4Sim got = bf16x4_uint2_to_float4_sim(u);
        check(f32_bits(got.x) == f32_bits(bf16_bits_to_f32(bf_vals[base + 0])), "bf16x4 unpack lane 0 bit-exact");
        check(f32_bits(got.y) == f32_bits(bf16_bits_to_f32(bf_vals[base + 1])), "bf16x4 unpack lane 1 bit-exact");
        check(f32_bits(got.z) == f32_bits(bf16_bits_to_f32(bf_vals[base + 2])), "bf16x4 unpack lane 2 bit-exact");
        check(f32_bits(got.w) == f32_bits(bf16_bits_to_f32(bf_vals[base + 3])), "bf16x4 unpack lane 3 bit-exact");
    }

    // Verify vec4 vs scalar parity on odd in_dim (scalar fallback) and large in_dim=2048 (BlockThreads=256 path).
    uint64_t rng = 0xCAFE1234D00D5678ULL;
    for (int in_dim : {77, 2048}) {
        const int out_dim = 16;
        const int tmp_stride = 4;
        const OwnedLoRA l0 = make_random_lora(rng, 4, in_dim, out_dim, 0.3f, 0u);
        const OwnedLoRA l1 = make_random_lora(rng, 3, in_dim, out_dim, 0.4f, 0u);
        alignas(16) std::vector<float> x(static_cast<size_t>(in_dim));
        for (float& xv : x) xv = det_rand(rng, 1.0f);
        std::vector<float> y_init(out_dim);
        for (float& yv : y_init) yv = det_rand(rng, 2.0f);

        std::vector<float> y_vec4 = y_init;
        std::vector<float> y_scalar = y_init;
        run_block1d_fused_gpu_mirror(&l0, 1.0f, &l1, nullptr, x.data(), y_vec4.data(),
                                     1, in_dim, out_dim, 10.0f, tmp_stride, 0, nullptr, true);
        run_block1d_fused_gpu_mirror(&l0, 1.0f, &l1, nullptr, x.data(), y_scalar.data(),
                                     1, in_dim, out_dim, 10.0f, tmp_stride, 0, nullptr, false);
        bool ok = true;
        for (int o = 0; o < out_dim; ++o) {
            if (!approx_eq(y_vec4[static_cast<size_t>(o)], y_scalar[static_cast<size_t>(o)], 1e-5f, 1e-5f)) {
                ok = false;
            }
        }
        check(ok, (in_dim == 77)
            ? "vec4 fallback: non-multiple-of-4 in_dim=77 matches scalar"
            : "vec4 MTile=1/256T: in_dim=2048 matches scalar");
    }
}

void test_degenerate_guards() {
    using namespace hf::nemochonk;
    float y_dummy = -1.0f;
    apply_3slot_lora_clamped_relu2_cpu_ref(nullptr, 0.0f, nullptr, nullptr, nullptr, nullptr, 1, 4, 10.0f);
    apply_3slot_lora_clamped_relu2_cpu_ref(nullptr, 0.0f, nullptr, nullptr, nullptr, &y_dummy, 0, 1, 10.0f);
    apply_3slot_lora_clamped_relu2_cpu_ref(nullptr, 0.0f, nullptr, nullptr, nullptr, &y_dummy, 1, 0, 10.0f);
    check(f32_bits(y_dummy) == f32_bits(-1.0f), "degenerate: M=0/out_dim=0/y=nullptr leave memory untouched");
}

// ----------------------------------------------------------------------------
// W7-17: K1s_int8 3-Slot Pack + RuntimeLoRAManager + Gate-Off CPU Tests
// ----------------------------------------------------------------------------
void quantize_s_vec_i8(
    const float* s_f32, // [M, 160]
    uint32_t M,
    std::vector<int32_t>& s_q8_i32,
    std::vector<float>& s_scales)
{
    namespace kp = hf::nemochonk::k1s_pack;
    s_q8_i32.assign(static_cast<size_t>(M) * static_cast<size_t>(kp::kPackedI32PerRow), 0);
    s_scales.assign(static_cast<size_t>(M) * static_cast<size_t>(kp::kNumGroups), 0.0f);
    for (uint32_t m = 0u; m < M; ++m) {
        for (int g = 0; g < kp::kNumGroups; ++g) {
            int8_t q[kp::kGroupSize];
            const float* src = s_f32 + static_cast<size_t>(m) * kp::kTotalRank + static_cast<size_t>(g) * kp::kGroupSize;
            const float sc = kp::quantize_group_sym_i8(src, q, kp::kGroupSize);
            s_scales[static_cast<size_t>(m) * kp::kNumGroups + static_cast<size_t>(g)] = sc;
            int32_t* dst = s_q8_i32.data() + static_cast<size_t>(m) * kp::kPackedI32PerRow + static_cast<size_t>(g) * kp::kPackedI32PerGrp;
            std::memcpy(dst, q, kp::kGroupSize);
        }
    }
}

void test_k1s_pack_3slot_full_and_partial() {
    namespace kp = hf::nemochonk::k1s_pack;
    using TP = hf::nemochonk::SwiftLoRAAdapter::TargetPair;
    uint64_t rng = 0x51A7BEEF12340001ULL;
    constexpr int N_out = 128;
    constexpr int in_dim = 64;
    constexpr uint32_t M = 4;

    // Build real SwiftLoRAAdapter::TargetPair slots:
    //   Slot 0 (r=64): native INT8 PerGroup(32) payload (zero-requant path)
    //   Slot 1 (r=32): native INT8 PerRow payload (zero-requant path at scale=1.0)
    //   Slot 2 (r=64): FP32 transposed fallback [rank, N_out]
    TP tp0;
    tp0.out_dim = N_out;
    tp0.in_dim = in_dim;
    tp0.rank = 64;
    tp0.int8_payload.rank = 64;
    tp0.int8_payload.out_dim = N_out;
    tp0.int8_payload.in_dim = in_dim;
    tp0.int8_payload.int8_ranks = 64;
    tp0.int8_payload.b_scale_mode = TP::Int8BScaleMode::PerGroup;
    tp0.int8_payload.rank_group_size = 32;
    tp0.int8_payload.populated = true;
    tp0.int8_payload.a_q8.assign(static_cast<size_t>(64) * in_dim, 1);
    tp0.int8_payload.a_scales_f16.assign(64, kp::f32_to_f16_bits(0.01f));
    tp0.int8_payload.b_q8.resize(static_cast<size_t>(N_out) * 64);
    tp0.int8_payload.b_scales_f16.resize(static_cast<size_t>(N_out) * 2);

    std::vector<float> b_full_ref(static_cast<size_t>(N_out) * kp::kTotalRank, 0.0f);
    for (int o = 0; o < N_out; ++o) {
        for (int g = 0; g < 2; ++g) {
            std::array<float, 32> grp{};
            for (int j = 0; j < 32; ++j) grp[static_cast<size_t>(j)] = det_rand(rng, 0.4f);
            int8_t* dq = tp0.int8_payload.b_q8.data() + static_cast<size_t>(o) * 64 + static_cast<size_t>(g) * 32;
            const float sc = kp::quantize_group_sym_i8(grp.data(), dq, 32);
            const uint16_t sc_h = kp::f32_to_f16_bits_clamped(sc);
            tp0.int8_payload.b_scales_f16[static_cast<size_t>(o) * 2 + static_cast<size_t>(g)] = sc_h;
            const float sc_dec = kp::f16_bits_to_f32(sc_h);
            for (int j = 0; j < 32; ++j) {
                b_full_ref[static_cast<size_t>(o) * kp::kTotalRank + static_cast<size_t>(g * 32 + j)] =
                    static_cast<float>(dq[j]) * sc_dec;
            }
        }
    }
    check(tp0.int8_payload.valid(), "k1s_pack: tp0 native PerGroup(32) Int8Payload valid");

    TP tp1;
    tp1.out_dim = N_out;
    tp1.in_dim = in_dim;
    tp1.rank = 32;
    tp1.int8_payload.rank = 32;
    tp1.int8_payload.out_dim = N_out;
    tp1.int8_payload.in_dim = in_dim;
    tp1.int8_payload.int8_ranks = 32;
    tp1.int8_payload.b_scale_mode = TP::Int8BScaleMode::PerRow;
    tp1.int8_payload.populated = true;
    tp1.int8_payload.a_q8.assign(static_cast<size_t>(32) * in_dim, 1);
    tp1.int8_payload.a_scales_f16.assign(32, kp::f32_to_f16_bits(0.01f));
    tp1.int8_payload.b_q8.resize(static_cast<size_t>(N_out) * 32);
    tp1.int8_payload.b_scales_f16.resize(static_cast<size_t>(N_out));
    for (int o = 0; o < N_out; ++o) {
        std::array<float, 32> grp{};
        for (int j = 0; j < 32; ++j) grp[static_cast<size_t>(j)] = det_rand(rng, 0.3f);
        int8_t* dq = tp1.int8_payload.b_q8.data() + static_cast<size_t>(o) * 32;
        const float sc = kp::quantize_group_sym_i8(grp.data(), dq, 32);
        const uint16_t sc_h = kp::f32_to_f16_bits_clamped(sc);
        tp1.int8_payload.b_scales_f16[static_cast<size_t>(o)] = sc_h;
        const float sc_dec = kp::f16_bits_to_f32(sc_h);
        for (int j = 0; j < 32; ++j) {
            b_full_ref[static_cast<size_t>(o) * kp::kTotalRank + 64 + static_cast<size_t>(j)] =
                static_cast<float>(dq[j]) * sc_dec;
        }
    }
    check(tp1.int8_payload.valid(), "k1s_pack: tp1 native PerRow Int8Payload valid");

    TP tp2;
    tp2.out_dim = N_out;
    tp2.in_dim = in_dim;
    tp2.rank = 64;
    tp2.b_transposed = true;
    tp2.b.resize(static_cast<size_t>(64) * N_out);
    const float sc2 = 0.75f;
    for (int k = 0; k < 64; ++k) {
        for (int o = 0; o < N_out; ++o) {
            const float v = det_rand(rng, 0.35f);
            tp2.b[static_cast<size_t>(k) * N_out + static_cast<size_t>(o)] = v;
            b_full_ref[static_cast<size_t>(o) * kp::kTotalRank + 96 + static_cast<size_t>(k)] = v * sc2;
        }
    }

    kp::K1sInt8Packed3SlotTarget packed;
    std::string err;
    const bool ok_pack = kp::pack_k1s_int8_3slot_pairs(
        N_out, &tp0, 1.0f, &tp1, 1.0f, &tp2, sc2, packed, false, &err);
    check(ok_pack, "k1s_pack: 64+32+64 build succeeds");
    check(packed.b_q8.size() == static_cast<size_t>(N_out) * 160u, "k1s_pack: b_q8 size N_out*160");
    check(packed.scale_b_f16.size() == static_cast<size_t>(N_out) * 5u, "k1s_pack: scale_b_f16 size N_out*5");
    check(!packed.has_dual_hi && packed.b_lo_q8.empty() && packed.scale_b_lo_f16.empty(),
          "k1s_pack: non-dual leaves b_lo empty");

    // Verify zero-requant bit-exact copy on Slot 0 (PerGroup=32) and Slot 1 (PerRow).
    bool exact_s0_s1 = true;
    for (int o = 0; o < N_out; ++o) {
        const size_t dst_off = static_cast<size_t>(o) * 160u;
        if (std::memcmp(packed.b_q8.data() + dst_off,
                        tp0.int8_payload.b_q8.data() + static_cast<size_t>(o) * 64u, 64u) != 0) {
            exact_s0_s1 = false;
        }
        if (packed.scale_b_f16[static_cast<size_t>(o) * 5u + 0u] != tp0.int8_payload.b_scales_f16[static_cast<size_t>(o) * 2u + 0u] ||
            packed.scale_b_f16[static_cast<size_t>(o) * 5u + 1u] != tp0.int8_payload.b_scales_f16[static_cast<size_t>(o) * 2u + 1u]) {
            exact_s0_s1 = false;
        }
        if (std::memcmp(packed.b_q8.data() + dst_off + 64u,
                        tp1.int8_payload.b_q8.data() + static_cast<size_t>(o) * 32u, 32u) != 0) {
            exact_s0_s1 = false;
        }
        if (packed.scale_b_f16[static_cast<size_t>(o) * 5u + 2u] != tp1.int8_payload.b_scales_f16[static_cast<size_t>(o)]) {
            exact_s0_s1 = false;
        }
    }
    check(exact_s0_s1, "k1s_pack: Slot 0 PerGroup(32) & Slot 1 PerRow zero-requant bit-exact");

    // Verify numerical parity + live alpha_0 = 0.0 / 1.0 / 1.15.
    std::vector<float> s_f32(static_cast<size_t>(M) * kp::kTotalRank);
    for (float& v : s_f32) v = det_rand(rng, 1.0f);
    std::vector<int32_t> s_q8;
    std::vector<float> s_scales;
    quantize_s_vec_i8(s_f32.data(), M, s_q8, s_scales);

    // Dequantized s for isolating B-packing error.
    std::vector<float> s_dq(static_cast<size_t>(M) * kp::kTotalRank);
    for (uint32_t m = 0u; m < M; ++m) {
        const int8_t* sq = reinterpret_cast<const int8_t*>(s_q8.data() + static_cast<size_t>(m) * kp::kPackedI32PerRow);
        for (int g = 0; g < kp::kNumGroups; ++g) {
            const float sc = s_scales[static_cast<size_t>(m) * kp::kNumGroups + static_cast<size_t>(g)];
            for (int j = 0; j < 32; ++j) {
                s_dq[static_cast<size_t>(m) * kp::kTotalRank + static_cast<size_t>(g * 32 + j)] =
                    static_cast<float>(sq[g * 32 + j]) * sc;
            }
        }
    }

    std::vector<float> y_a0(static_cast<size_t>(M) * N_out);
    std::vector<float> y_a1(static_cast<size_t>(M) * N_out);
    std::vector<float> y_a115(static_cast<size_t>(M) * N_out);
    check(kp::eval_k1s_int8_packed_cpu_ref(packed, s_q8.data(), s_scales.data(), M, 0.0f, y_a0.data()),
          "k1s_pack: eval alpha_0=0.0 succeeds");
    check(kp::eval_k1s_int8_packed_cpu_ref(packed, s_q8.data(), s_scales.data(), M, 1.0f, y_a1.data()),
          "k1s_pack: eval alpha_0=1.0 succeeds");
    check(kp::eval_k1s_int8_packed_cpu_ref(packed, s_q8.data(), s_scales.data(), M, 1.15f, y_a115.data()),
          "k1s_pack: eval alpha_0=1.15 succeeds");

    // Reject out-of-range alpha_0.
    check(!kp::eval_k1s_int8_packed_cpu_ref(packed, s_q8.data(), s_scales.data(), M, -0.01f, y_a0.data()),
          "k1s_pack: rejects alpha_0 < 0.0");
    check(!kp::eval_k1s_int8_packed_cpu_ref(packed, s_q8.data(), s_scales.data(), M, 1.16f, y_a0.data()),
          "k1s_pack: rejects alpha_0 > 1.15");
    check(!kp::eval_k1s_int8_packed_cpu_ref(packed, s_q8.data(), s_scales.data(), M,
                                            std::numeric_limits<float>::quiet_NaN(), y_a0.data()),
          "k1s_pack: rejects NaN alpha_0");

    // Check max error vs reference across alpha_0 = 0.0 / 1.0 / 1.15 and linearity of Slot 0 gain.
    auto max_err_for_alpha = [&](float alpha0, const std::vector<float>& got) -> float {
        float me = 0.0f;
        for (uint32_t m = 0u; m < M; ++m) {
            for (int o = 0; o < N_out; ++o) {
                float ref = 0.0f;
                for (int k = 0; k < kp::kTotalRank; ++k) {
                    const float gain = (k < 64) ? alpha0 : 1.0f;
                    ref += b_full_ref[static_cast<size_t>(o) * kp::kTotalRank + static_cast<size_t>(k)] *
                           s_dq[static_cast<size_t>(m) * kp::kTotalRank + static_cast<size_t>(k)] * gain;
                }
                me = std::max(me, std::fabs(got[static_cast<size_t>(m) * N_out + static_cast<size_t>(o)] - ref));
            }
        }
        return me;
    };
    check(max_err_for_alpha(0.0f, y_a0) < 0.02f, "k1s_pack: alpha_0=0.0 matches ref");
    check(max_err_for_alpha(1.0f, y_a1) < 0.03f, "k1s_pack: alpha_0=1.0 matches ref");
    check(max_err_for_alpha(1.15f, y_a115) < 0.035f, "k1s_pack: alpha_0=1.15 matches ref");

    // Exact linearity: (y_a115 - y_a0) == 1.15 * (y_a1 - y_a0).
    bool alpha_linear = true;
    for (size_t i = 0; i < y_a0.size(); ++i) {
        const float lhs = y_a115[i] - y_a0[i];
        const float rhs = 1.15f * (y_a1[i] - y_a0[i]);
        if (!approx_eq(lhs, rhs, 1e-5f, 1e-5f)) alpha_linear = false;
    }
    check(alpha_linear, "k1s_pack: live alpha_0=1.15 scales Slot 0 linearly relative to alpha_0=0.0");

    // Partial 64+0+32 packing: Slot 1 (group 2) and Slot 2 upper half (group 4) MUST be zero!
    TP tp2_32;
    tp2_32.out_dim = N_out;
    tp2_32.in_dim = in_dim;
    tp2_32.rank = 32;
    tp2_32.b_transposed = false;
    tp2_32.b.resize(static_cast<size_t>(N_out) * 32);
    for (float& v : tp2_32.b) v = det_rand(rng, 0.3f);

    kp::K1sInt8Packed3SlotTarget partial;
    check(kp::pack_k1s_int8_3slot_pairs(
              N_out, &tp0, 1.0f, static_cast<const TP*>(nullptr), 0.0f, &tp2_32, 1.0f, partial, false, &err),
          "k1s_pack: partial 64+0+32 build succeeds");
    check(partial.slot_ranks[0] == 64 && partial.slot_ranks[1] == 0 && partial.slot_ranks[2] == 32,
          "k1s_pack: partial slot_ranks == {64, 0, 32}");
    bool zero_pad_ok = true;
    for (int o = 0; o < N_out; ++o) {
        const size_t base = static_cast<size_t>(o) * 160u;
        for (int k = 64; k < 96; ++k) {
            if (partial.b_q8[base + static_cast<size_t>(k)] != 0) zero_pad_ok = false;
        }
        for (int k = 128; k < 160; ++k) {
            if (partial.b_q8[base + static_cast<size_t>(k)] != 0) zero_pad_ok = false;
        }
        if (partial.scale_b_f16[static_cast<size_t>(o) * 5u + 2u] != 0u) zero_pad_ok = false;
        if (partial.scale_b_f16[static_cast<size_t>(o) * 5u + 4u] != 0u) zero_pad_ok = false;
    }
    check(zero_pad_ok, "k1s_pack: partial 64+0+32 zero-pads groups 2 and 4 identically");

    // alpha_0=0.0 on partial 64+0+32 must bit-exactly match 0+0+32!
    kp::K1sInt8Packed3SlotTarget only_s2;
    check(kp::pack_k1s_int8_3slot_pairs(
              N_out, static_cast<const TP*>(nullptr), 0.0f,
              static_cast<const TP*>(nullptr), 0.0f, &tp2_32, 1.0f, only_s2, false, &err),
          "k1s_pack: 0+0+32 build succeeds");
    std::vector<float> y_p0(static_cast<size_t>(M) * N_out);
    std::vector<float> y_s2(static_cast<size_t>(M) * N_out);
    check(kp::eval_k1s_int8_packed_cpu_ref(partial, s_q8.data(), s_scales.data(), M, 0.0f, y_p0.data()),
          "k1s_pack: eval partial alpha_0=0.0 ok");
    check(kp::eval_k1s_int8_packed_cpu_ref(only_s2, s_q8.data(), s_scales.data(), M, 1.0f, y_s2.data()),
          "k1s_pack: eval 0+0+32 ok");
    bool exact_zero_alpha = true;
    for (size_t i = 0; i < y_p0.size(); ++i) {
        if (f32_bits(y_p0[i]) != f32_bits(y_s2[i])) exact_zero_alpha = false;
    }
    check(exact_zero_alpha, "k1s_pack: partial 64+0+32 alpha_0=0.0 is bit-exact with 0+0+32");
}

void test_k1s_pack_dual_int8_and_vram_core_v6() {
    namespace kp = hf::nemochonk::k1s_pack;
    using TP = hf::nemochonk::SwiftLoRAAdapter::TargetPair;
    uint64_t rng = 0xD0A11A78CAFE0002ULL;
    constexpr int N_out = 128;
    constexpr int in_dim = 64;
    constexpr uint32_t M = 2;

    // Strong outlier on group 0 so Dual-INT8 residual strictly cuts error.
    TP tp0_f32;
    tp0_f32.out_dim = N_out;
    tp0_f32.in_dim = in_dim;
    tp0_f32.rank = 64;
    tp0_f32.b_transposed = false;
    tp0_f32.b.resize(static_cast<size_t>(N_out) * 64);
    for (int o = 0; o < N_out; ++o) {
        for (int k = 0; k < 64; ++k) {
            float v = det_rand(rng, 0.05f);
            if (k == 0) v = (o & 1) ? 4.0f : -4.0f;
            tp0_f32.b[static_cast<size_t>(o) * 64 + static_cast<size_t>(k)] = v;
        }
    }

    kp::K1sInt8Packed3SlotTarget pk_single, pk_dual;
    std::string err;
    check(kp::pack_k1s_int8_3slot_pairs(
              N_out, &tp0_f32, 1.0f, static_cast<const TP*>(nullptr), 0.0f,
              static_cast<const TP*>(nullptr), 0.0f, pk_single, false, &err),
          "k1s_pack: single-INT8 build ok");
    check(kp::pack_k1s_int8_3slot_pairs(
              N_out, &tp0_f32, 1.0f, static_cast<const TP*>(nullptr), 0.0f,
              static_cast<const TP*>(nullptr), 0.0f, pk_dual, true, &err),
          "k1s_pack: Dual-INT8 FP32 fallback build ok");
    check(pk_dual.has_dual_hi &&
          pk_dual.b_lo_q8.size() == static_cast<size_t>(N_out) * 32u &&
          pk_dual.scale_b_lo_f16.size() == static_cast<size_t>(N_out),
          "k1s_pack: Dual-INT8 allocates exact B_lo_q8/scale_B_lo_f16 shapes");
    check(pk_dual.b_vram_bytes() == pk_single.b_vram_bytes() + static_cast<uint64_t>(N_out) * 34u,
          "k1s_pack: Dual-INT8 exact +34*N_out byte accounting");

    // Verify Dual-INT8 improves accuracy over single INT8 on group 0 outlier matrix.
    std::vector<float> s_f32(static_cast<size_t>(M) * kp::kTotalRank, 0.0f);
    for (uint32_t m = 0u; m < M; ++m) {
        for (int k = 0; k < 32; ++k) s_f32[static_cast<size_t>(m) * kp::kTotalRank + static_cast<size_t>(k)] = det_rand(rng, 1.0f);
    }
    std::vector<int32_t> s_q8;
    std::vector<float> s_scales;
    quantize_s_vec_i8(s_f32.data(), M, s_q8, s_scales);

    std::vector<float> y_single(static_cast<size_t>(M) * N_out);
    std::vector<float> y_dual(static_cast<size_t>(M) * N_out);
    check(kp::eval_k1s_int8_packed_cpu_ref(pk_single, s_q8.data(), s_scales.data(), M, 1.0f, y_single.data()),
          "k1s_pack: eval single-INT8 ok");
    check(kp::eval_k1s_int8_packed_cpu_ref(pk_dual, s_q8.data(), s_scales.data(), M, 1.0f, y_dual.data()),
          "k1s_pack: eval Dual-INT8 ok");

    double mse_single = 0.0, mse_dual = 0.0;
    for (uint32_t m = 0u; m < M; ++m) {
        const int8_t* sq = reinterpret_cast<const int8_t*>(s_q8.data() + static_cast<size_t>(m) * kp::kPackedI32PerRow);
        const float sc0 = s_scales[static_cast<size_t>(m) * kp::kNumGroups];
        for (int o = 0; o < N_out; ++o) {
            double ref = 0.0;
            for (int k = 0; k < 32; ++k) {
                ref += static_cast<double>(tp0_f32.b[static_cast<size_t>(o) * 64 + static_cast<size_t>(k)]) *
                       static_cast<double>(sq[k]) * static_cast<double>(sc0);
            }
            const double es = static_cast<double>(y_single[static_cast<size_t>(m) * N_out + static_cast<size_t>(o)]) - ref;
            const double ed = static_cast<double>(y_dual[static_cast<size_t>(m) * N_out + static_cast<size_t>(o)]) - ref;
            mse_single += es * es;
            mse_dual += ed * ed;
        }
    }
    check(mse_dual * 10.0 < mse_single, "k1s_pack: Dual-INT8 cuts outlier MSE by >10x vs single-INT8");

    // Native Int8Payload Dual-INT8 copy path (b_hi_q8/b_hi_scales_f16 -> b_lo_q8/scale_b_lo_f16).
    TP tp0_native;
    tp0_native.out_dim = N_out;
    tp0_native.in_dim = in_dim;
    tp0_native.rank = 64;
    tp0_native.int8_payload.rank = 64;
    tp0_native.int8_payload.out_dim = N_out;
    tp0_native.int8_payload.in_dim = in_dim;
    tp0_native.int8_payload.int8_ranks = 64;
    tp0_native.int8_payload.b_scale_mode = TP::Int8BScaleMode::PerGroup;
    tp0_native.int8_payload.rank_group_size = 32;
    tp0_native.int8_payload.populated = true;
    tp0_native.int8_payload.a_q8.assign(static_cast<size_t>(64) * in_dim, 0);
    tp0_native.int8_payload.a_scales_f16.assign(64, kp::f32_to_f16_bits(0.01f));
    tp0_native.int8_payload.b_q8.assign(static_cast<size_t>(N_out) * 64, 3);
    tp0_native.int8_payload.b_scales_f16.assign(static_cast<size_t>(N_out) * 2, kp::f32_to_f16_bits(0.02f));
    tp0_native.int8_payload.b_hi_q8.assign(static_cast<size_t>(N_out) * 32, -5);
    tp0_native.int8_payload.b_hi_scales_f16.assign(static_cast<size_t>(N_out), kp::f32_to_f16_bits(0.001f));
    check(tp0_native.int8_payload.valid(), "k1s_pack: native Dual-INT8 Int8Payload valid");
    kp::K1sInt8Packed3SlotTarget pk_native_dual;
    check(kp::pack_k1s_int8_3slot_pairs(
              N_out, &tp0_native, 1.0f, static_cast<const TP*>(nullptr), 0.0f,
              static_cast<const TP*>(nullptr), 0.0f, pk_native_dual, false, &err),
          "k1s_pack: native Dual-INT8 copy build ok");
    check(pk_native_dual.has_dual_hi &&
          pk_native_dual.b_lo_q8 == tp0_native.int8_payload.b_hi_q8 &&
          pk_native_dual.scale_b_lo_f16 == tp0_native.int8_payload.b_hi_scales_f16,
          "k1s_pack: native Dual-INT8 bit-exact copy of b_hi_q8/b_hi_scales_f16");

    // Exact >=49% VRAM reduction across all 152 Core-v6 targets (3-slot r=192 BF16 -> R=160 K1s_int8).
    uint64_t total_packed = 0u;
    uint64_t total_bf16_192 = 0u;
    uint64_t total_bf16_160 = 0u;
    int total_targets = 0;
    for (const auto& t : kp::kCoreV6Targets) {
        total_targets += t.count;
        std::vector<int8_t> dummy_q(static_cast<size_t>(t.d_out * 64), 0);
        std::vector<uint16_t> dummy_sc(static_cast<size_t>(t.d_out * 2), 0u);
        std::array<kp::K1sPackSlotInput, 3> slots;
        slots[0] = {64, t.d_out, t.d_in, 1.0f, dummy_q.data(), dummy_sc.data(), nullptr, 2u, 32, nullptr, false, nullptr, nullptr, false};
        slots[1] = {32, t.d_out, t.d_in, 1.0f, dummy_q.data(), dummy_sc.data(), nullptr, 2u, 32, nullptr, false, nullptr, nullptr, false};
        slots[2] = {64, t.d_out, t.d_in, 1.0f, dummy_q.data(), dummy_sc.data(), nullptr, 2u, 32, nullptr, false, nullptr, nullptr, false};
        kp::K1sInt8Packed3SlotTarget pk;
        check(kp::K1sInt8Packed3SlotTarget::build(t.d_out, slots, pk, &err), "k1s_pack: Core-v6 target build ok");
        total_packed += pk.vram_bytes() * static_cast<uint64_t>(t.count);
        total_bf16_192 += pk.bf16_3slot_baseline_bytes(192) * static_cast<uint64_t>(t.count);
        total_bf16_160 += pk.bf16_3slot_baseline_bytes() * static_cast<uint64_t>(t.count);
    }
    const double sav_vs_192 = 1.0 - static_cast<double>(total_packed) / static_cast<double>(total_bf16_192);
    const double sav_vs_160 = 1.0 - static_cast<double>(total_packed) / static_cast<double>(total_bf16_160);
    std::printf("[INFO] Core-v6 K1s_int8 (%d targets): packed=%.2f MiB vs BF16 r=192 %.2f MiB (saved %.2f MiB, %.2f%%) | vs BF16 R=160 %.2f MiB (saved %.2f%%)\n",
                total_targets,
                static_cast<double>(total_packed) / static_cast<double>(kp::kMiB),
                static_cast<double>(total_bf16_192) / static_cast<double>(kp::kMiB),
                static_cast<double>(total_bf16_192 - total_packed) / static_cast<double>(kp::kMiB),
                sav_vs_192 * 100.0,
                static_cast<double>(total_bf16_160) / static_cast<double>(kp::kMiB),
                sav_vs_160 * 100.0);
    check(total_targets == 152, "k1s_pack: Core-v6 has exactly 152 targets");
    check(sav_vs_192 >= 0.49, "k1s_pack: Core-v6 152-target VRAM reduction >= 49% vs BF16 r=192");
}

void test_lora_int8_device_gate_default_off() {
    using namespace hf::nemochonk;
    hf::env::unset("NEFON_LORA_INT8_DEVICE");
    unset_env_raw("MEGASLOT_LORA_INT8_DEVICE");

    // Default MUST be off (strict opt-in).
    check(!parse_lora_int8_device_env(), "int8_device gate: default unset -> false");
    check(!lora_int8_device_enabled(), "int8_device gate: cached default -> false");

    for (const char* f : {"0", "false", "FALSE", "off", "no", "maybe", ""}) {
        set_env_raw("NEFON_LORA_INT8_DEVICE", f);
        check(!parse_lora_int8_device_env(), "int8_device gate: falsy/non-optin -> false");
    }
    for (const char* t : {"1", "true", "TRUE", "on", "ON", "yes", "YES"}) {
        set_env_raw("NEFON_LORA_INT8_DEVICE", t);
        check(parse_lora_int8_device_env(), "int8_device gate: strict truthy -> true");
    }

    // Precedence check: MEGASLOT_LORA_INT8_DEVICE overrides NEFON_LORA_INT8_DEVICE.
    set_env_raw("NEFON_LORA_INT8_DEVICE", "1");
    set_env_raw("MEGASLOT_LORA_INT8_DEVICE", "0");
    check(!parse_lora_int8_device_env(), "int8_device gate: MEGASLOT=0 overrides NEFON=1");
    unset_env_raw("MEGASLOT_LORA_INT8_DEVICE");
    unset_env_raw("NEFON_LORA_INT8_DEVICE");

    // RuntimeLoRAManager CPU-only lifecycle & dispatch guard.
    RuntimeLoRAManager mgr;
    check(mgr.num_k1s_targets() == 0u, "RuntimeLoRAManager: starts empty");
    check(mgr.total_k1s_int8_bytes() == 0u, "RuntimeLoRAManager: 0 bytes allocated");
    check(mgr.find_k1s_target(0) == nullptr, "RuntimeLoRAManager: find_k1s_target(0) null");
    DeviceK1sInt8Target invalid_t;
    check(!invalid_t.valid(), "DeviceK1sInt8Target: default invalid");
    check(!dispatch_k1s_int8_stage2(invalid_t, nullptr, nullptr, nullptr, nullptr, nullptr, 1u, 1.0f),
          "dispatch_k1s_int8_stage2: CPU-only guard returns false");
}

// Pure C++20 reference mirror of plan_k1s_int8_stage2_slices in nemochonk_runtime_lora.cu (W8-4 FIX 2).
struct K1sStage2SliceRef {
    bool use_wmma = false;
    uint32_t m_offset = 0u;
    uint32_t m_count = 0u;
};

bool plan_k1s_int8_stage2_slices_ref(
    uint32_t M,
    bool use_dual_hi,
    std::vector<K1sStage2SliceRef>& out_slices,
    uint32_t sudot4_max_m = 4u,
    uint32_t wmma_min_m = 8u,
    uint32_t wmma_max_m = 16u)
{
    out_slices.clear();
    if (M == 0u || sudot4_max_m == 0u || wmma_min_m == 0u || wmma_max_m < wmma_min_m) {
        return false;
    }
    if (use_dual_hi && M >= wmma_min_m) {
        return false;
    }
    if (M < wmma_min_m) {
        uint32_t m0 = 0u;
        while (m0 < M) {
            const uint32_t chunk = std::min(sudot4_max_m, M - m0);
            out_slices.push_back(K1sStage2SliceRef{false, m0, chunk});
            m0 += chunk;
        }
        return true;
    }
    uint32_t q = M / wmma_max_m;
    const uint32_t r = M % wmma_max_m;
    uint32_t m0 = 0u;
    if (r == 0u) {
        for (uint32_t i = 0u; i < q; ++i) {
            out_slices.push_back(K1sStage2SliceRef{true, m0, wmma_max_m});
            m0 += wmma_max_m;
        }
        return true;
    }
    if (r >= wmma_min_m) {
        for (uint32_t i = 0u; i < q; ++i) {
            out_slices.push_back(K1sStage2SliceRef{true, m0, wmma_max_m});
            m0 += wmma_max_m;
        }
        out_slices.push_back(K1sStage2SliceRef{true, m0, r});
        return true;
    }
    if (q == 0u || (wmma_max_m + r) < (2u * wmma_min_m)) {
        return false;
    }
    for (uint32_t i = 0u; i + 1u < q; ++i) {
        out_slices.push_back(K1sStage2SliceRef{true, m0, wmma_max_m});
        m0 += wmma_max_m;
    }
    const uint32_t first_tail = wmma_min_m;
    const uint32_t second_tail = (wmma_max_m + r) - first_tail;
    if (second_tail < wmma_min_m || second_tail > wmma_max_m) {
        return false;
    }
    out_slices.push_back(K1sStage2SliceRef{true, m0, first_tail});
    m0 += first_tail;
    out_slices.push_back(K1sStage2SliceRef{true, m0, second_tail});
    return true;
}

void test_w8_4_k1s_stage2_slice_decomposition() {
    std::vector<K1sStage2SliceRef> sl;

    // M = 0 must fail closed.
    check(!plan_k1s_int8_stage2_slices_ref(0u, false, sl), "k1s_stage2: M=0 fails closed");
    check(!plan_k1s_int8_stage2_slices_ref(0u, true, sl), "k1s_stage2: M=0 dual_hi fails closed");

    // Explicit cases: M = 5, 7 (pure pre-WHT sudot4), M = 17, 20 (pure post-WHT WMMA).
    check(plan_k1s_int8_stage2_slices_ref(5u, false, sl) &&
          sl.size() == 2u && !sl[0].use_wmma && sl[0].m_offset == 0u && sl[0].m_count == 4u &&
          !sl[1].use_wmma && sl[1].m_offset == 4u && sl[1].m_count == 1u,
          "k1s_stage2: M=5 -> sudot4 [4, 1]");
    check(plan_k1s_int8_stage2_slices_ref(7u, false, sl) &&
          sl.size() == 2u && !sl[0].use_wmma && sl[0].m_offset == 0u && sl[0].m_count == 4u &&
          !sl[1].use_wmma && sl[1].m_offset == 4u && sl[1].m_count == 3u,
          "k1s_stage2: M=7 -> sudot4 [4, 3]");
    check(plan_k1s_int8_stage2_slices_ref(7u, true, sl) &&
          sl.size() == 2u && !sl[0].use_wmma && !sl[1].use_wmma &&
          sl[0].m_count == 4u && sl[1].m_count == 3u,
          "k1s_stage2: M=7 dual_hi -> pure sudot4 [4, 3]");
    check(plan_k1s_int8_stage2_slices_ref(17u, false, sl) &&
          sl.size() == 2u && sl[0].use_wmma && sl[0].m_offset == 0u && sl[0].m_count == 8u &&
          sl[1].use_wmma && sl[1].m_offset == 8u && sl[1].m_count == 9u,
          "k1s_stage2: M=17 -> pure wmma [8, 9] (no mixed WHT)");
    check(plan_k1s_int8_stage2_slices_ref(20u, false, sl) &&
          sl.size() == 2u && sl[0].use_wmma && sl[0].m_offset == 0u && sl[0].m_count == 8u &&
          sl[1].use_wmma && sl[1].m_offset == 8u && sl[1].m_count == 12u,
          "k1s_stage2: M=20 -> pure wmma [8, 12] (no mixed WHT)");
    check(plan_k1s_int8_stage2_slices_ref(33u, false, sl) &&
          sl.size() == 3u && sl[0].use_wmma && sl[0].m_count == 16u &&
          sl[1].use_wmma && sl[1].m_count == 8u &&
          sl[2].use_wmma && sl[2].m_count == 9u,
          "k1s_stage2: M=33 -> pure wmma [16, 8, 9]");

    // Fail-closed: use_dual_hi && M >= 8 must always return false.
    for (uint32_t M : {8u, 9u, 12u, 16u, 17u, 20u, 32u, 64u}) {
        check(!plan_k1s_int8_stage2_slices_ref(M, true, sl) && sl.empty(),
              "k1s_stage2: use_dual_hi && M>=8 fails closed");
    }

    // Exhaustive invariant sweep for M = 1..128.
    for (uint32_t M = 1u; M <= 128u; ++M) {
        const bool ok_single = plan_k1s_int8_stage2_slices_ref(M, false, sl);
        check(ok_single && !sl.empty(), "k1s_stage2: single-INT8 plan succeeds for M in [1,128]");
        const bool want_wmma = (M >= 8u);
        uint32_t cursor = 0u;
        for (const auto& s : sl) {
            check(s.use_wmma == want_wmma, "k1s_stage2: homogeneous kernel kind (no WHT mixing)");
            check(s.m_offset == cursor, "k1s_stage2: contiguous non-overlapping offset");
            if (want_wmma) {
                check(s.m_count >= 8u && s.m_count <= 16u, "k1s_stage2: WMMA slice in [8, 16]");
            } else {
                check(s.m_count >= 1u && s.m_count <= 4u, "k1s_stage2: sudot4 slice in [1, 4]");
            }
            cursor += s.m_count;
        }
        check(cursor == M, "k1s_stage2: exact coverage of [0, M)");

        const bool ok_dual = plan_k1s_int8_stage2_slices_ref(M, true, sl);
        check(ok_dual == (M < 8u), "k1s_stage2: dual-INT8 allowed iff M < 8");
    }
}

} // namespace

int main() {
    test_env_precedence();
    test_clamped_relu2_parity();
    test_all_8_slot_combinations();
    test_phase_gating_and_ystride_padding();
    test_vec4_alignment_and_unpack();
    test_degenerate_guards();
    test_k1s_pack_3slot_full_and_partial();
    test_k1s_pack_dual_int8_and_vram_core_v6();
    test_lora_int8_device_gate_default_off();
    test_w8_4_k1s_stage2_slice_decomposition();

    std::printf("test_block1d_lora_fused_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
