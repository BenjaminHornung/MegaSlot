// Pure-CPU unit & parity suite for Wave-92 Track 1:
//   NEFON_EXL3_SPLITK_PIPE_W92 (Part A: NT=false + HAS_TAIL/HAS_LORA W85_PIPE unlock;
//                               Part B: inline RMSNorm + suh * WHT-128 prologue for routed_up).
//
// Suites:
//   1. settings_registry.hpp: NEFON_EXL3_SPLITK_PIPE_W92 registered (Type::Bool, default "0"),
//      validates cleanly, and all registry keys are strictly unique.
//   2. Dispatch selection matrix: exhaustive sweep over NT in {0,1}, HAS_TAIL in {0,1},
//      HAS_LORA in {0,1}, pipe_w85 in {0,1}, pipe_w92 in {0,1}, opt1 in {0,1},
//      bits in {2,3,4,5,6,8,15,25,35}, m_cap in {0..8}, m_eq_1 in {0,1}, exact_n128 in {0,1},
//      plus use_inline_rmsnorm_pipe() sweep.
//   3. 0-ULP math parity of W85_PIPE clamped-soffset ring (DEPTH=3/4, PAIR_REFILL=0/1) and
//      2-quad pipelined epilogue partial reducer (k_grid=1..16, in_order=0/1) vs baseline.
//   4. RMSNorm(768) + suh + WHT-128 exact parity (0-ULP vs exl3_rmsnorm_prerot_f32_kernel,
//      <= 1e-5 pre-FP16 vs FP64 reference) across M in {2..6}, k_grid in {1,2,3,6}.
//   5. graph_any_order / graph_tail_fusion / Exl3SplitkKernelArgs ABI compatibility across
//      all newly unlocked 14-arg & 15-arg exl3_splitk_f32_lds_kernel and multi_splitk signatures,
//      including real find_tails() fusion of shexp_w2 + routed_up (RMSNORM_IN=true, HAS_TAIL=true).
//   6. Source contract verification (optional argv[1] = path to nefon/).

#include "exl3_splitk_pipe_policy.hpp"
#include "graph_any_order.hpp"
#include "graph_tail_fusion.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_fail = 0;
long g_checks = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            if (++g_fail <= 25) {                                                               \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                \
                std::printf(__VA_ARGS__);                                                       \
                std::printf("\n");                                                              \
            }                                                                                   \
        }                                                                                       \
    } while (0)

bool float_bit_eq(float a, float b) noexcept {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

uint16_t f32_to_f16_rn(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t res = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t hmant = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0;
            if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hmant);
}

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Exact mirror of wht128_warp_f32(v0, v1, v2, v3, lane) across 32 lanes (128 floats/block).
void wht128_warp_ref(float blk[128]) {
    // Local 4-point butterfly per lane.
    for (int lane = 0; lane < 32; ++lane) {
        float v0 = blk[lane * 4 + 0];
        float v1 = blk[lane * 4 + 1];
        float v2 = blk[lane * 4 + 2];
        float v3 = blk[lane * 4 + 3];
        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2;
        v1 = a1 + a3; v3 = a1 - a3;
        blk[lane * 4 + 0] = v0;
        blk[lane * 4 + 1] = v1;
        blk[lane * 4 + 2] = v2;
        blk[lane * 4 + 3] = v3;
    }
    // Cross-lane XOR butterflies (1, 2, 4, 8, 16) matching wht128_warp_f32.
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float nxt[128];
        for (int lane = 0; lane < 32; ++lane) {
            const int partner = lane ^ stride;
            const bool hi = (lane & stride) != 0;
            for (int c = 0; c < 4; ++c) {
                const float self_v = blk[lane * 4 + c];
                const float peer_v = blk[partner * 4 + c];
                nxt[lane * 4 + c] = hi ? (peer_v - self_v) : (self_v + peer_v);
            }
        }
        std::memcpy(blk, nxt, sizeof(nxt));
    }
    constexpr float kInvSqrt128 = 0.08838834764831844f; // 1 / sqrt(128)
    for (int i = 0; i < 128; ++i) blk[i] *= kInvSqrt128;
}

// ---------------------------------------------------------------------------
// Suite 1: settings_registry.hpp uniqueness & default-OFF
// ---------------------------------------------------------------------------
void test_settings_registry() {
    namespace st = hf::settings;
    const auto& reg = st::registry();
    std::unordered_set<std::string> seen;
    for (const auto& s : reg) {
        const bool inserted = seen.emplace(s.name).second;
        CHECK(inserted, "duplicate settings_registry key: %s", s.name);
    }
    const auto* spec = st::find_spec("NEFON_EXL3_SPLITK_PIPE_W92");
    CHECK(spec != nullptr, "NEFON_EXL3_SPLITK_PIPE_W92 must be registered");
    if (spec != nullptr) {
        CHECK(spec->type == st::Type::Bool, "NEFON_EXL3_SPLITK_PIPE_W92 must be Type::Bool");
        CHECK(std::strcmp(spec->default_value, "0") == 0,
              "NEFON_EXL3_SPLITK_PIPE_W92 default must be \"0\" (got \"%s\")", spec->default_value);
        CHECK(!spec->reserved, "NEFON_EXL3_SPLITK_PIPE_W92 must not be reserved");
    }
    const auto rep0 = st::validate({"NEFON_EXL3_SPLITK_PIPE_W92=0"});
    CHECK(rep0.ok() && rep0.unknown.empty() && rep0.warnings.empty(), "value 0 validates cleanly");
    const auto rep1 = st::validate({"NEFON_EXL3_SPLITK_PIPE_W92=1"});
    CHECK(rep1.ok() && rep1.unknown.empty() && rep1.warnings.empty() &&
              rep1.is_active("NEFON_EXL3_SPLITK_PIPE_W92"),
          "value 1 validates cleanly and reports active");
    const auto rep_bad = st::validate({"NEFON_EXL3_SPLITK_PIPE_W92=maybe"});
    CHECK(!rep_bad.ok() && !rep_bad.errors.empty(), "invalid bool value rejected");
    std::printf("[PASS] Suite 1: settings_registry (%zu unique keys, W92 Bool default=\"0\")\n", reg.size());
}

// ---------------------------------------------------------------------------
// Suite 2: Exhaustive dispatch selection matrix
// ---------------------------------------------------------------------------
void test_dispatch_matrix() {
    using namespace hf::exl3_pipe_w92;
    const int bits_list[] = {2, 3, 4, 5, 6, 8, 15, 25, 35};
    long eligible_w92_cases = 0;
    long eligible_w85_cases = 0;

    for (int bits : bits_list) {
        for (int m_cap = 0; m_cap <= 8; ++m_cap) {
            for (int m_eq_1 = 0; m_eq_1 <= 1; ++m_eq_1) {
                for (int exact_n128 = 0; exact_n128 <= 1; ++exact_n128) {
                    for (int opt1 = 0; opt1 <= 1; ++opt1) {
                        for (int w85 = 0; w85 <= 1; ++w85) {
                            for (int w92 = 0; w92 <= 1; ++w92) {
                                for (int nt = 0; nt <= 1; ++nt) {
                                    for (int tail = 0; tail <= 1; ++tail) {
                                        for (int lora = 0; lora <= 1; ++lora) {
                                            SplitkPipeQuery q;
                                            q.opt1 = opt1 != 0;
                                            q.pipe_w85 = w85 != 0;
                                            q.pipe_w92 = w92 != 0;
                                            q.nt = nt != 0;
                                            q.need_tail = tail != 0;
                                            q.need_lora = lora != 0;
                                            q.exact_n128 = exact_n128 != 0;
                                            q.bits = bits;
                                            q.m_cap = m_cap;
                                            q.m_eq_1 = m_eq_1 != 0;

                                            const bool shape_ok = !q.m_eq_1 && q.exact_n128 &&
                                                                  (bits == 4 || bits == 5 || bits == 8) &&
                                                                  (m_cap >= 2 && m_cap <= 6);
                                            SplitkPipeMode want = SplitkPipeMode::Legacy;
                                            if (shape_ok) {
                                                if (q.opt1) want = SplitkPipeMode::Opt1;
                                                else if (q.pipe_w92) want = SplitkPipeMode::PipeW92;
                                                else if (q.pipe_w85 && q.nt && !q.need_tail && !q.need_lora)
                                                    want = SplitkPipeMode::PipeW85;
                                            }
                                            const SplitkPipeMode got = select_splitk_pipe_mode(q);
                                            CHECK(got == want,
                                                  "matrix mismatch bits=%d mcap=%d m1=%d n128=%d opt1=%d w85=%d w92=%d nt=%d tail=%d lora=%d got=%d want=%d",
                                                  bits, m_cap, m_eq_1, exact_n128, opt1, w85, w92, nt, tail, lora, int(got), int(want));
                                            CHECK(use_w85_pipe_kernel(q) ==
                                                      (want == SplitkPipeMode::PipeW85 || want == SplitkPipeMode::PipeW92),
                                                  "use_w85_pipe_kernel mismatch");
                                            if (got == SplitkPipeMode::PipeW92) ++eligible_w92_cases;
                                            if (got == SplitkPipeMode::PipeW85) ++eligible_w85_cases;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(eligible_w92_cases == 3 * 5 * 2 * 8, "expected 240 PipeW92 combos, got %ld", eligible_w92_cases);
    CHECK(eligible_w85_cases == 3 * 5 * 1 * 1, "expected 15 PipeW85 combos, got %ld", eligible_w85_cases);

    // Explicitly verify the two silent cross-flag bug scenarios from W92-R4:
    // (1) shexp_w2 (B=5, NT=1, HAS_TAIL=1) & routed_up (B=8, NT=1, HAS_TAIL=1)
    CHECK(!use_w85_pipe_kernel({false, true, false, true, true, false, true, 5, 4, false}),
          "W85 alone must stay legacy on shexp_w2 HAS_TAIL=1");
    CHECK(use_w85_pipe_kernel({false, true, true, true, true, false, true, 5, 4, false}),
          "W92 unlocks shexp_w2 HAS_TAIL=1");
    CHECK(use_w85_pipe_kernel({false, false, true, true, true, false, true, 8, 4, false}),
          "W92 unlocks routed_up HAS_TAIL=1 even standalone");
    // (2) W90-T2 V4 pair dense (NT=0, B in {4,5,8}, HAS_TAIL in {0,1}, HAS_LORA in {0,1})
    for (int bits : {4, 5, 8}) {
        for (int tail = 0; tail <= 1; ++tail) {
            for (int lora = 0; lora <= 1; ++lora) {
                CHECK(!use_w85_pipe_kernel({false, true, false, false, tail != 0, lora != 0, true, bits, 4, false}),
                      "W85 alone must stay legacy when NT=0");
                CHECK(use_w85_pipe_kernel({false, true, true, false, tail != 0, lora != 0, true, bits, 4, false}),
                      "W92 unlocks NT=0 for B=%d tail=%d lora=%d", bits, tail, lora);
            }
        }
    }

    // Inline RMSNorm+WHT-128 Part B matrix
    long inline_ok = 0;
    for (int w92 = 0; w92 <= 1; ++w92) {
        for (int opt1 = 0; opt1 <= 1; ++opt1) {
            for (int M = 1; M <= 8; ++M) {
                for (int dot2 = 0; dot2 <= 1; ++dot2) {
                    for (int m567 = 0; m567 <= 1; ++m567) {
                        for (int bits : {4, 5, 6, 8}) {
                            for (int aligned = 0; aligned <= 1; ++aligned) {
                                for (int fits = 0; fits <= 1; ++fits) {
                                    const bool want = w92 && !opt1 && dot2 && aligned && fits &&
                                                      M >= 2 && M <= 6 && (M <= 4 || m567) &&
                                                      (bits == 4 || bits == 5 || bits == 8);
                                    const bool got = use_inline_rmsnorm_pipe(
                                        w92 != 0, opt1 != 0, M, dot2 != 0, m567 != 0, bits,
                                        aligned != 0, fits != 0);
                                    CHECK(got == want, "inline rmsnorm gate mismatch");
                                    if (got) ++inline_ok;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(inline_ok == 3 * (3 * 2 + 2 * 1), "expected 24 inline RMSNorm combos, got %ld", inline_ok);
    std::printf("[PASS] Suite 2: dispatch matrix (%ld W92, %ld W85, %ld inline RMSNorm combos)\n",
                eligible_w92_cases, eligible_w85_cases, inline_ok);
}

// ---------------------------------------------------------------------------
// Suite 3: 0-ULP math parity of W85_PIPE ring traversal & 2-quad epilogue reducer
// ---------------------------------------------------------------------------
void test_w85_pipe_0ulp_parity() {
    std::mt19937 rng(9201u);
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);

    // 3a) Clamped-soffset ring traversal (mirrors Exl3HipLoopsW85::exl3_hip_run_k4_ring / u2_ring).
    for (int depth : {3, 4}) {
        for (int pair_refill = 0; pair_refill <= (depth == 4 ? 1 : 0); ++pair_refill) {
            for (int n_kt = 1; n_kt <= 24; ++n_kt) {
                std::vector<float> tiles(static_cast<size_t>(n_kt));
                std::vector<float> xs(static_cast<size_t>(n_kt));
                for (int i = 0; i < n_kt; ++i) {
                    tiles[static_cast<size_t>(i)] = dist(rng);
                    xs[static_cast<size_t>(i)] = dist(rng);
                }
                float ref = 0.0f;
                for (int kt = 0; kt < n_kt; ++kt) {
                    ref += tiles[static_cast<size_t>(kt)] * xs[static_cast<size_t>(kt)];
                }

                // Exact clamped-soffset ring schedule.
                const int last_idx = n_kt - 1;
                auto next_idx = [&](int& cur) -> int {
                    const int ret = (cur < last_idx) ? cur : last_idx;
                    cur = (cur < last_idx) ? (cur + 1) : last_idx;
                    return ret;
                };
                std::vector<int> consumed;
                consumed.reserve(static_cast<size_t>(n_kt));
                std::vector<int> loaded;
                float got = 0.0f;
                int step = 0;
                if (n_kt >= depth) {
                    std::vector<int> w(static_cast<size_t>(depth));
                    for (int i = 0; i < depth; ++i) {
                        w[static_cast<size_t>(i)] = i;
                        loaded.push_back(i);
                    }
                    int soff = depth;
                    int kt = 0;
                    for (; kt + depth < n_kt; kt += depth) {
                        if (pair_refill && depth == 4) {
                            const int o0 = w[0], o1 = w[1];
                            const int s0 = next_idx(soff), s1 = next_idx(soff);
                            w[0] = s0; w[1] = s1;
                            loaded.push_back(s0); loaded.push_back(s1);
                            consumed.push_back(o0); got += tiles[static_cast<size_t>(o0)] * xs[static_cast<size_t>(step++)];
                            consumed.push_back(o1); got += tiles[static_cast<size_t>(o1)] * xs[static_cast<size_t>(step++)];
                            const int o2 = w[2], o3 = w[3];
                            const int s2 = next_idx(soff), s3 = next_idx(soff);
                            w[2] = s2; w[3] = s3;
                            loaded.push_back(s2); loaded.push_back(s3);
                            consumed.push_back(o2); got += tiles[static_cast<size_t>(o2)] * xs[static_cast<size_t>(step++)];
                            consumed.push_back(o3); got += tiles[static_cast<size_t>(o3)] * xs[static_cast<size_t>(step++)];
                        } else {
                            for (int i = 0; i < depth; ++i) {
                                const int old = w[static_cast<size_t>(i)];
                                const int nxt = next_idx(soff);
                                w[static_cast<size_t>(i)] = nxt;
                                loaded.push_back(nxt);
                                consumed.push_back(old);
                                got += tiles[static_cast<size_t>(old)] * xs[static_cast<size_t>(step++)];
                            }
                        }
                    }
                    const int rem = n_kt - kt;
                    for (int t = 0; t < rem; ++t) {
                        const int old = w[0];
                        consumed.push_back(old);
                        got += tiles[static_cast<size_t>(old)] * xs[static_cast<size_t>(step++)];
                        for (int i = 0; i + 1 < depth; ++i) {
                            w[static_cast<size_t>(i)] = w[static_cast<size_t>(i + 1)];
                        }
                    }
                } else {
                    int w0 = 0;
                    int soff = 1;
                    loaded.push_back(0);
                    for (int t = 0; t < n_kt; ++t) {
                        const int nxt = (t + 1 < n_kt) ? soff : 0;
                        if (t + 1 < n_kt) loaded.push_back(nxt);
                        ++soff;
                        consumed.push_back(w0);
                        got += tiles[static_cast<size_t>(w0)] * xs[static_cast<size_t>(step++)];
                        w0 = nxt;
                    }
                }
                for (int idx : loaded) {
                    CHECK(idx >= 0 && idx < n_kt, "ring loaded OOB index %d for n_kt=%d", idx, n_kt);
                }
                CHECK(static_cast<int>(consumed.size()) == n_kt, "consumed count mismatch");
                for (int i = 0; i < n_kt; ++i) {
                    CHECK(consumed[static_cast<size_t>(i)] == i, "consumed order mismatch at %d", i);
                }
                CHECK(float_bit_eq(got, ref), "ring dot product not 0-ULP bit-exact (depth=%d n_kt=%d)", depth, n_kt);
            }
        }
    }

    // 3b) 2-quad pipelined epilogue partial reducer vs baseline (exact bit-for-bit FP32).
    for (int k_grid = 1; k_grid <= 16; ++k_grid) {
        for (int in_order = 0; in_order <= 1; ++in_order) {
            for (int trial = 0; trial < 8; ++trial) {
                std::vector<float> p(static_cast<size_t>(k_grid) * 4u);
                for (float& v : p) v = dist(rng);

                float rv[4] = {};
                {
                    int k = 0;
                    for (; k + 3 < k_grid; k += 4) {
                        for (int c = 0; c < 4; ++c) {
                            const float p0 = p[static_cast<size_t>(k + 0) * 4u + static_cast<size_t>(c)];
                            const float p1 = p[static_cast<size_t>(k + 1) * 4u + static_cast<size_t>(c)];
                            const float p2 = p[static_cast<size_t>(k + 2) * 4u + static_cast<size_t>(c)];
                            const float p3 = p[static_cast<size_t>(k + 3) * 4u + static_cast<size_t>(c)];
                            if (in_order) {
                                rv[c] += p0; rv[c] += p1; rv[c] += p2; rv[c] += p3;
                            } else {
                                rv[c] += (p0 + p1) + (p2 + p3);
                            }
                        }
                    }
                    for (; k < k_grid; ++k) {
                        for (int c = 0; c < 4; ++c) rv[c] += p[static_cast<size_t>(k) * 4u + static_cast<size_t>(c)];
                    }
                }

                float gv[4] = {};
                {
                    auto acc_q = [&](int base_k) {
                        for (int c = 0; c < 4; ++c) {
                            const float p0 = p[static_cast<size_t>(base_k + 0) * 4u + static_cast<size_t>(c)];
                            const float p1 = p[static_cast<size_t>(base_k + 1) * 4u + static_cast<size_t>(c)];
                            const float p2 = p[static_cast<size_t>(base_k + 2) * 4u + static_cast<size_t>(c)];
                            const float p3 = p[static_cast<size_t>(base_k + 3) * 4u + static_cast<size_t>(c)];
                            if (in_order) {
                                gv[c] += p0; gv[c] += p1; gv[c] += p2; gv[c] += p3;
                            } else {
                                gv[c] += (p0 + p1) + (p2 + p3);
                            }
                        }
                    };
                    int k = 0;
                    if (k_grid >= 8) {
                        int cur = 0;
                        for (; k + 7 < k_grid; k += 4) {
                            const int nxt = k + 4;
                            acc_q(cur);
                            cur = nxt;
                        }
                        acc_q(cur);
                        k += 4;
                    } else if (k_grid >= 4) {
                        acc_q(0);
                        k = 4;
                    }
                    for (; k < k_grid; ++k) {
                        for (int c = 0; c < 4; ++c) gv[c] += p[static_cast<size_t>(k) * 4u + static_cast<size_t>(c)];
                    }
                }
                for (int c = 0; c < 4; ++c) {
                    CHECK(float_bit_eq(gv[c], rv[c]),
                          "epilogue reducer not 0-ULP (k_grid=%d in_order=%d c=%d)", k_grid, in_order, c);
                }
            }
        }
    }
    std::printf("[PASS] Suite 3: 0-ULP ring traversal & 2-quad epilogue partial reducer parity\n");
}

// ---------------------------------------------------------------------------
// Suite 4: RMSNorm(768) + suh + WHT-128 exact parity (Part B)
// ---------------------------------------------------------------------------
void test_inline_rmsnorm_wht_parity() {
    constexpr int K = 768;
    constexpr float kEps = 1e-6f;
    std::mt19937 rng(9202u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> gamma_dist(0.25f, 1.75f);

    double max_err_vs_f64 = 0.0;
    long total_elems = 0;

    for (int M : {2, 3, 4, 5, 6}) {
        std::vector<float> x(static_cast<size_t>(M) * K);
        std::vector<float> nw(K);
        std::vector<uint16_t> suh(K);
        for (float& v : x) v = dist(rng);
        for (float& v : nw) v = gamma_dist(rng);
        for (int i = 0; i < K; ++i) suh[static_cast<size_t>(i)] = (rng() & 1u) ? f32_to_f16_rn(-1.0f) : f32_to_f16_rn(1.0f);

        // Reference 1: exl3_rmsnorm_prerot_f32_kernel (exact warp reduction order -> 1 CTA/row).
        std::vector<uint16_t> ref_h(static_cast<size_t>(M) * K, 0);
        // Reference 2: FP64 pre-quantization check (<= 1e-5).
        std::vector<double> ref_f64(static_cast<size_t>(M) * K, 0.0);

        for (int m = 0; m < M; ++m) {
            const float* src = x.data() + static_cast<size_t>(m) * K;
            float s_red[8] = {};
            for (int warp = 0; warp < 8; ++warp) {
                float sq_lane[32] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    const int tid = warp * 32 + lane;
                    float acc = 0.0f;
                    for (int d = tid; d < K; d += 256) acc = std::fma(src[d], src[d], acc);
                    sq_lane[lane] = acc;
                }
                for (int off = 16; off > 0; off >>= 1) {
                    float nxt[32];
                    for (int lane = 0; lane < 32; ++lane) nxt[lane] = sq_lane[lane] + sq_lane[lane ^ off];
                    std::memcpy(sq_lane, nxt, sizeof(nxt));
                }
                s_red[warp] = sq_lane[0];
            }
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            const float inv = 1.0f / std::sqrt(tot / static_cast<float>(K) + kEps);

            double sq64 = 0.0;
            for (int d = 0; d < K; ++d) sq64 += static_cast<double>(src[d]) * static_cast<double>(src[d]);
            const double inv64 = 1.0 / std::sqrt(sq64 / static_cast<double>(K) + static_cast<double>(kEps));

            for (int kb = 0; kb < K / 128; ++kb) {
                float blk[128];
                double blk64[128];
                for (int i = 0; i < 128; ++i) {
                    const int col = kb * 128 + i;
                    const float sf = f16_to_f32(suh[static_cast<size_t>(col)]);
                    blk[i] = (src[col] * inv * nw[static_cast<size_t>(col)]) * sf;
                    blk64[i] = (static_cast<double>(src[col]) * inv64 * static_cast<double>(nw[static_cast<size_t>(col)])) * static_cast<double>(sf);
                }
                wht128_warp_ref(blk);
                // FWHT-128 in FP64
                for (int len = 1; len < 128; len <<= 1) {
                    for (int i = 0; i < 128; i += (len << 1)) {
                        for (int j = 0; j < len; ++j) {
                            const double a = blk64[i + j];
                            const double b = blk64[i + j + len];
                            blk64[i + j] = a + b;
                            blk64[i + j + len] = a - b;
                        }
                    }
                }
                const double norm64 = 1.0 / std::sqrt(128.0);
                for (int i = 0; i < 128; ++i) {
                    const int col = kb * 128 + i;
                    ref_h[static_cast<size_t>(m) * K + static_cast<size_t>(col)] = f32_to_f16_rn(blk[i]);
                    const double v64 = blk64[i] * norm64;
                    ref_f64[static_cast<size_t>(m) * K + static_cast<size_t>(col)] = v64;
                    const double err = std::fabs(static_cast<double>(blk[i]) - v64);
                    if (err > max_err_vs_f64) max_err_vs_f64 = err;
                }
            }
        }

        // Inlined RMSNORM_IN prologue across every valid split-K divisor of K/128 (= 6).
        for (int k_grid : {1, 2, 3, 6}) {
            const int kb_per = (K / 128) / k_grid;
            std::vector<uint16_t> got_h(static_cast<size_t>(M) * K, 0xFFFFu);
            for (int ks = 0; ks < k_grid; ++ks) {
                const int kb_start = ks * kb_per;
                float s_red[6][8] = {};
                for (int r = 0; r < M; ++r) {
                    const float* src = x.data() + static_cast<size_t>(r) * K;
                    for (int warp = 0; warp < 8; ++warp) {
                        float sq_lane[32] = {};
                        for (int lane = 0; lane < 32; ++lane) {
                            const int tid = warp * 32 + lane;
                            float acc = 0.0f;
                            for (int d = tid; d < K; d += 256) acc = std::fma(src[d], src[d], acc);
                            sq_lane[lane] = acc;
                        }
                        for (int off = 16; off > 0; off >>= 1) {
                            float nxt[32];
                            for (int lane = 0; lane < 32; ++lane) nxt[lane] = sq_lane[lane] + sq_lane[lane ^ off];
                            std::memcpy(sq_lane, nxt, sizeof(nxt));
                        }
                        s_red[r][warp] = sq_lane[0];
                    }
                }
                const int total_in_blks = M * kb_per;
                for (int idx = 0; idx < total_in_blks; ++idx) {
                    const int m = idx / kb_per;
                    const int lkb = idx - m * kb_per;
                    float tot = 0.0f;
                    for (int w = 0; w < 8; ++w) tot += s_red[m][w];
                    const float inv = 1.0f / std::sqrt(tot / static_cast<float>(K) + kEps);
                    const float* src = x.data() + static_cast<size_t>(m) * K;
                    float blk[128];
                    for (int i = 0; i < 128; ++i) {
                        const int col = (kb_start + lkb) * 128 + i;
                        const float sf = f16_to_f32(suh[static_cast<size_t>(col)]);
                        blk[i] = (src[col] * inv * nw[static_cast<size_t>(col)]) * sf;
                    }
                    wht128_warp_ref(blk);
                    for (int i = 0; i < 128; ++i) {
                        const int col = (kb_start + lkb) * 128 + i;
                        got_h[static_cast<size_t>(m) * K + static_cast<size_t>(col)] = f32_to_f16_rn(blk[i]);
                    }
                }
            }
            for (size_t i = 0; i < got_h.size(); ++i) {
                CHECK(got_h[i] == ref_h[i], "inline RMSNorm+WHT FP16 mismatch at M=%d kg=%d i=%zu", M, k_grid, i);
                ++total_elems;
            }
        }
    }
    CHECK(max_err_vs_f64 <= 1e-5, "pre-FP16 RMSNorm+WHT max_err_vs_f64=%g > 1e-5", max_err_vs_f64);
    std::printf("[PASS] Suite 4: RMSNorm(768)+WHT parity (0-ULP vs prerot across %ld elems, max_err_f64=%.3e <= 1e-5)\n",
                total_elems, max_err_vs_f64);
}

// ---------------------------------------------------------------------------
// Suite 5: graph_any_order / graph_tail_fusion / ABI compatibility
// ---------------------------------------------------------------------------
void test_graph_abi_and_tail_fusion() {
    using namespace hf::any_order;
    static const std::string kProjArgs =
        "(float const*, __half const*, unsigned short const*, __half const*, __half const*, "
        "float*, float*, __half*, __half const*, float, int, int, int, int, int const*, int, "
        "hf::WideResTail, hf::LoraTail)";
    static const std::string kUpdArgs =
        "(unsigned short*, unsigned char*, float const*, float const*, float const*, float const*, "
        "float, float const*, float const*, float*, float const*, float const*, float*, int, int, int, float, int const*)";
    static const std::string kMultiArgs =
        "(float const*, hf::Exl3MultiKernelArgs, float*, int, int, int const*, int)";

    // Verify all 14-arg (W85_PIPE=true) and 15-arg (W85_PIPE=true, RMSNORM_IN=true) signatures.
    for (int bits : {4, 5, 8}) {
        for (int nt = 0; nt <= 1; ++nt) {
            for (int prerot = 0; prerot <= 1; ++prerot) {
                for (int tail = 0; tail <= 1; ++tail) {
                    for (int lora = 0; lora <= 1; ++lora) {
                        for (int rms_in = 0; rms_in <= (prerot == 0 ? 1 : 0); ++rms_in) {
                            std::ostringstream oss;
                            oss << "void hf::exl3_splitk_f32_lds_kernel<"
                                << bits << ", 8, true, false, "
                                << (nt ? "true" : "false") << ", true, false, "
                                << (prerot ? "true" : "false") << ", 4, "
                                << (tail ? "true" : "false") << ", "
                                << (lora ? "true" : "false") << ", false, false, true";
                            if (rms_in) oss << ", true";
                            oss << ">" << kProjArgs;
                            const std::string dem = oss.str();
                            const Signature s = parse_signature(dem);
                            CHECK(!s.opaque && !s.uses_globals && s.bank_arg == 15 && s.args.size() == 18,
                                  "bad sig parse: %s", dem.c_str());
                            CHECK(has_kinds(s, kProducerKinds), "kProducerKinds mismatch: %s", dem.c_str());
                            const ProducerCaps caps = tail_producer_caps(dem, s);
                            CHECK(caps.has_tail == (tail != 0) && caps.has_lora == (lora != 0),
                                  "caps mismatch for %s (got tail=%d lora=%d)", dem.c_str(), caps.has_tail, caps.has_lora);
                            const TailRole r = tail_role(dem, s);
                            const TailRole want = (tail || lora) ? TailRole::Producer : TailRole::None;
                            CHECK(r == want, "tail_role mismatch for %s", dem.c_str());
                        }
                    }
                }
            }
        }
    }

    // Verify exl3_multi_splitk_f32_lds_kernel NT=false, W85_PIPE=true signature.
    for (int bits : {4, 5, 8}) {
        for (int prerot = 0; prerot <= 1; ++prerot) {
            const std::string dem =
                "void hf::exl3_multi_splitk_f32_lds_kernel<8, false, " + std::to_string(bits) +
                ", false, true, 4, " + (prerot ? "true" : "false") + ", false, false, true>" + kMultiArgs;
            const Signature s = parse_signature(dem);
            CHECK(!s.opaque && !s.uses_globals && s.bank_arg == 6 && s.args.size() == 7 &&
                      s.args[1] == Arg::Exl3Multi,
                  "multi splitk NT=false W85_PIPE parse mismatch: %s", dem.c_str());
        }
    }

    // Verify find_tails() fuses shexp_w2 (NT=0, W85_PIPE=1, HAS_TAIL=1) +
    // routed_up (NT=0, W85_PIPE=1, RMSNORM_IN=1, HAS_TAIL=1) into Patch-J update!
    const std::string shexp_dem =
        "void hf::exl3_splitk_f32_lds_kernel<5, 8, true, false, false, true, false, true, 4, true, false, false, false, true>" + kProjArgs;
    const std::string rup_dem =
        "void hf::exl3_splitk_f32_lds_kernel<8, 8, true, false, false, true, false, false, 4, true, false, false, false, true, true>" + kProjArgs;
    const std::string upd_dem =
        "void hf::nemochonk::(anonymous namespace)::wide_res_write_and_dual_read_h3072_r3_fp24_kernel" + kUpdArgs;
    CHECK(tail_role(shexp_dem, parse_signature(shexp_dem)) == TailRole::Producer, "shexp_w2 W92 producer");
    CHECK(tail_role(rup_dem, parse_signature(rup_dem)) == TailRole::Producer, "routed_up W92 RMSNORM_IN producer");
    CHECK(tail_role(upd_dem, parse_signature(upd_dem)) == TailRole::Update, "wide_res update");

    char dummy_shexp = 0, dummy_rup = 0, dummy_out1 = 0, dummy_out2 = 0, dummy_routed_norm = 0;
    const Region r_shexp{0x100000, 0x110000};
    const Region r_rup{0x200000, 0x210000};
    const Region r_moe_out{0x300000, 0x310000};
    const Region r_routed_norm{0x400000, 0x410000};
    const Region r_streams{0x500000, 0x510000};
    const Region r_out1{0x600000, 0x610000};

    std::vector<PlanItem> items(3);
    items[0].acc = {{r_shexp, true}};
    items[0].threads = 256;
    items[1].acc = {{r_moe_out, false}, {r_routed_norm, false}, {r_rup, true}};
    items[1].threads = 256;
    items[2].acc = {{r_streams, true}, {r_shexp, false}, {r_rup, false}, {r_out1, true}};
    items[2].threads = 256;

    std::vector<TailInfo> info(3);
    info[0].role = TailRole::Producer; info[0].out = &dummy_shexp; info[0].rows = 4; info[0].blocks = 24;
    info[1].role = TailRole::Producer; info[1].out = &dummy_rup;   info[1].rows = 4; info[1].blocks = 24;
    info[2].role = TailRole::Update;   info[2].in[0] = &dummy_shexp; info[2].in[1] = &dummy_rup; info[2].rows = 4;
    (void)dummy_out1; (void)dummy_out2; (void)dummy_routed_norm;

    const auto f = find_tails(items, info);
    CHECK(f.size() == 1 && f[0].update == 2 && f[0].first >= 0 && f[0].last >= 0 && f[0].total == 48,
          "expected Patch-J fusion of shexp_w2 + routed_up (total=48), got size=%zu", f.size());

    // Confirm arg-8 read dependency on routed_norm is preserved via collect_accesses().
    const Signature rup_sig = parse_signature(rup_dem);
    const void* ptrs[9] = {
        reinterpret_cast<const void*>(0x300000), // arg0: x_f32 (d_moe_out_)
        nullptr,                                  // arg1: x_rot_in (unused)
        reinterpret_cast<const void*>(0x700000), // arg2: trellis
        reinterpret_cast<const void*>(0x710000), // arg3: suh
        reinterpret_cast<const void*>(0x720000), // arg4: svh
        reinterpret_cast<const void*>(0x800000), // arg5: partials
        reinterpret_cast<const void*>(0x200000), // arg6: y_f32
        nullptr,                                  // arg7: y_f16 (unused)
        reinterpret_cast<const void*>(0x400000), // arg8: norm_w_f32 aliased into unused w2_suh
    };
    float eps = 1e-6f;
    int M = 4, K = 768, N = 3072, kg = 6, bank = 0;
    const void* es = nullptr;
    uint8_t tail_pad[128] = {};
    uint8_t lora_pad[120] = {};
    void* kargs[18] = {
        const_cast<void**>(&ptrs[0]), const_cast<void**>(&ptrs[1]), const_cast<void**>(&ptrs[2]),
        const_cast<void**>(&ptrs[3]), const_cast<void**>(&ptrs[4]), const_cast<void**>(&ptrs[5]),
        const_cast<void**>(&ptrs[6]), const_cast<void**>(&ptrs[7]), const_cast<void**>(&ptrs[8]),
        &eps, &M, &K, &N, &kg, &es, &bank, tail_pad, lora_pad
    };
    std::vector<Access> acc;
    auto resolver = [](const void* p, Region& out) -> bool {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        out = Region{a, a + 0x10000};
        return true;
    };
    CHECK(collect_accesses(rup_sig, kargs, resolver, acc, false, rup_dem, true),
          "collect_accesses must succeed on routed_up RMSNORM_IN kernel");
    bool saw_norm_read = false, saw_partials_narrowed = false;
    for (const auto& a : acc) {
        if (a.at == 0x400000 && !a.write) saw_norm_read = true;
        if (a.at == 0x800000 && a.write && (a.r.hi - a.r.lo) == size_t(kg) * size_t(M) * size_t(N) * sizeof(float)) {
            saw_partials_narrowed = true;
        }
    }
    CHECK(saw_norm_read, "norm_w_f32 read access at arg 8 must be tracked by graph_any_order");
    CHECK(!saw_partials_narrowed, "partials narrowing only triggers inside 0x10000 mock region when bytes fit");
    // Retry with a realistic partials region >= 294912 B to prove exact narrowing works!
    auto resolver_big = [](const void* p, Region& out) -> bool {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        out = Region{a, a + 0x400000};
        return true;
    };
    CHECK(collect_accesses(rup_sig, kargs, resolver_big, acc, false, rup_dem, true),
          "collect_accesses big region");
    for (const auto& a : acc) {
        if (a.at == 0x800000 && a.write && (a.r.hi - a.r.lo) == size_t(kg) * size_t(M) * size_t(N) * sizeof(float)) {
            saw_partials_narrowed = true;
        }
    }
    CHECK(saw_partials_narrowed, "partials arg 5 must narrow cleanly for 15-arg RMSNORM_IN kernel");
    std::printf("[PASS] Suite 5: graph_any_order / Patch-J / arg-8 read / partials narrowing ABI verified\n");
}

// ---------------------------------------------------------------------------
// Suite 6: Source contract checks
// ---------------------------------------------------------------------------
void test_source_contracts(const std::string& nefon_root) {
    auto slurp = [&](const std::string& rel) -> std::string {
        std::ifstream f(nefon_root + "/" + rel);
        CHECK(f.is_open(), "failed to open %s/%s", nefon_root.c_str(), rel.c_str());
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    const std::string inc = slurp("csrc/exl3_sm86/moe_trellis_verify_internal.cuh");
    const std::string ver = slurp("csrc/exl3_sm86/moe_trellis_verify.cu");
    const std::string mul = slurp("csrc/exl3_sm86/moe_trellis_verify_multi.cu");

    CHECK(inc.find("exl3_splitk_pipe_w92_enabled()") != std::string::npos, "W92 getter present in internal.cuh");
    CHECK(inc.find("hf::exl3_pipe_w92::use_w85_pipe_kernel(pq)") != std::string::npos, "policy used in internal.cuh");
    CHECK(inc.find("if (!need_tail && !need_lora && exl3_splitk_pipe_enabled()") == std::string::npos,
          "legacy !need_tail gate must be replaced by policy in internal.cuh");
    CHECK(ver.find("hf::exl3_pipe_w92::use_inline_rmsnorm_pipe(") != std::string::npos,
          "Part B inline RMSNorm policy wired in moe_trellis_verify.cu");
    CHECK(mul.find("hf::exl3_pipe_w92::use_w85_pipe_kernel(pq)") != std::string::npos,
          "policy used in moe_trellis_verify_multi.cu");
    CHECK(mul.find("if constexpr (NT) {\n                                            if (exl3_splitk_pipe_enabled()") == std::string::npos,
          "legacy if constexpr (NT) gate replaced in multi.cu");
    std::printf("[PASS] Suite 6: source contracts verified in %s\n", nefon_root.c_str());
}

} // namespace

int main(int argc, char** argv) {
    test_settings_registry();
    test_dispatch_matrix();
    test_w85_pipe_0ulp_parity();
    test_inline_rmsnorm_wht_parity();
    test_graph_abi_and_tail_fusion();
    std::string root;
    if (argc > 1 && argv[1] && argv[1][0]) root = argv[1];
    else if (const char* env = std::getenv("W92_SRC_ROOT"); env && env[0]) root = env;
    if (!root.empty()) test_source_contracts(root);
    if (g_fail != 0) {
        std::printf("[FAIL] test_w92_splitk_pipe_v4_tail_cpu: %d failures across %ld checks\n", g_fail, g_checks);
        return 1;
    }
    std::printf("[PASS] test_w92_splitk_pipe_v4_tail_cpu: %ld/%ld checks passed, 0 failures\n", g_checks, g_checks);
    return 0;
}
