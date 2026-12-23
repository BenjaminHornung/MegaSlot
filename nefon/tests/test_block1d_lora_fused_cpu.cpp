// Standalone CPU verification for Block-1D LoRA Speed (vec4 Stage 1 + fused ClampedReLU2 Stage 2).
// Compile & run with ASan + UBSan (0% GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -I nefon/include nefon/tests/test_block1d_lora_fused_cpu.cpp
//       -o /tmp/test_block1d_lora_fused_cpu
//   /tmp/test_block1d_lora_fused_cpu

#define NEFON_RUNTIME_LORA_CPU_ONLY 1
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

} // namespace

int main() {
    test_env_precedence();
    test_clamped_relu2_parity();
    test_all_8_slot_combinations();
    test_phase_gating_and_ystride_padding();
    test_vec4_alignment_and_unpack();
    test_degenerate_guards();

    std::printf("test_block1d_lora_fused_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
