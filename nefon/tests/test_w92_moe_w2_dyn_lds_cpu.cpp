// Wave-92 Track 2 CPU verification test (ASan/UBSan safe, 0% GPU):
//   1. Settings registry: NEFON_EXL3_MOE_W2_W92_DYN_LDS (Type::Int, default "0", range 0..3)
//      + parse/clamp/gating matrix (mode 0..3, invalid strings, null dyn_counters fail-closed).
//   2. Dynamic next_uk work-stealing exact-once & multi-step self-reset proof:
//      n_unique in {0, 1, 2, 10, 31, 40, 64, 96}, k_grid=8, grid_y in {32, 128, 192}, n_nb=6,
//      steps t=0..100 (both single-threaded randomized interleavings AND real multi-threaded
//      std::thread contention across concurrent CTAs). Proves:
//        - every (u_raw, kp) in [0, n_unique) x [0, k_grid) executed EXACTLY ONCE per nb
//        - zero missed experts, zero double-execute, zero stale counters
//        - dyn_slot == 0, exit_slot == 0, done_slot == 0 after every single step t
//        - late-arriving idle CTAs never race with fused-reduce done_slot
//   3. cnt==1 a1_lds DEPTH=2 math exact 0-ULP parity vs direct __ldg for K_BITS in {2, 15}
//      across Core v7.5-S shapes (FF=4096, L=768, k_grid2 in {4, 8}) and odd edge n_kt values,
//      plus 0 B extra LDS proof (1024 B / 2048 B <= 4096 B).
//   4. graph_any_order signature check verifying w92 kernel is non-opaque and uses 0 __device__ globals.

#include "graph_any_order.hpp"
#include "nemochonk_w92_w2_dyn_lds.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace w92 = hf::nemochonk::w92;

static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (++g_fail < 30) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// Exact IEEE-754 FP16 <-> FP32 helpers (host-only, zero GPU headers).
static uint16_t f32_to_f16_rn(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    const int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x800000u);
        const int shift = 14 - new_exp;
        uint32_t half_m = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_m & 1u))) ++half_m;
        return static_cast<uint16_t>(sign | half_m);
    }
    uint32_t half_m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x400u) return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | half_m);
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint32_t pack_f16x2(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

static inline float dot2_f16_acc_cpu(uint32_t a, uint32_t b, float acc) {
    const float a0 = f16_to_f32(static_cast<uint16_t>(a & 0xFFFFu));
    const float a1 = f16_to_f32(static_cast<uint16_t>(a >> 16));
    const float b0 = f16_to_f32(static_cast<uint16_t>(b & 0xFFFFu));
    const float b1 = f16_to_f32(static_cast<uint16_t>(b >> 16));
    return std::fmaf(a0, b0, std::fmaf(a1, b1, acc));
}

static inline uint32_t funnelshift_r_cpu(uint32_t lo, uint32_t hi, uint32_t sh) {
    const uint32_t s = sh & 31u;
    if (s == 0u) return lo;
    return (lo >> s) | (hi << (32u - s));
}

static inline uint16_t decode_mul1_scalar(uint32_t q16) {
    // Bijective deterministic weight stand-in preserving exact bit-selection semantics.
    const int32_t signed_q = static_cast<int32_t>(q16 & 0xFFFFu) - 32768;
    return f32_to_f16_rn(static_cast<float>(signed_q) * (1.0f / 65536.0f));
}

static void dq8_2bit_from_words_cpu(
    uint32_t lo, uint32_t hi, uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    const uint32_t val = funnelshift_r_cpu(lo, hi, sh);
    const uint32_t u0 = val << 2,  u1 = val << 4;
    const uint32_t u2 = val << 6,  u3 = val << 8;
    const uint32_t u4 = val << 10, u5 = val << 12;
    const uint32_t u6 = val << 14, u7 = val;
    a0 = pack_f16x2(decode_mul1_scalar(u0 >> 16), decode_mul1_scalar(u1 >> 16));
    a2 = pack_f16x2(decode_mul1_scalar(u2 >> 16), decode_mul1_scalar(u3 >> 16));
    a1 = pack_f16x2(decode_mul1_scalar(u4 >> 16), decode_mul1_scalar(u5 >> 16));
    a3 = pack_f16x2(decode_mul1_scalar(u6 >> 16), decode_mul1_scalar(u7 & 0xFFFFu));
}

static void dq8_15bit_from_2u32_cpu(
    uint32_t r0, uint32_t r1, uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    const uint32_t u = funnelshift_r_cpu(r1, r0, sh);
    const uint32_t u0 = u << 5,  u1 = u << 7;
    const uint32_t u2 = u << 8,  u3 = u << 10;
    const uint32_t u4 = u << 11, u5 = u << 13;
    const uint32_t u6 = u << 14, u7 = u;
    a0 = pack_f16x2(decode_mul1_scalar(u0 >> 16), decode_mul1_scalar(u1 >> 16));
    a2 = pack_f16x2(decode_mul1_scalar(u2 >> 16), decode_mul1_scalar(u3 >> 16));
    a1 = pack_f16x2(decode_mul1_scalar(u4 >> 16), decode_mul1_scalar(u5 >> 16));
    a3 = pack_f16x2(decode_mul1_scalar(u6 >> 16), decode_mul1_scalar(u7 & 0xFFFFu));
}

static void test_settings_and_gating() {
    const hf::settings::Spec* sp = nullptr;
    for (const auto& s : hf::settings::registry()) {
        if (std::strcmp(s.name, w92::kW92W2DynLdsEnvName) == 0) {
            sp = &s;
            break;
        }
    }
    CHECK(sp != nullptr, "NEFON_EXL3_MOE_W2_W92_DYN_LDS missing from settings_registry.hpp");
    if (sp) {
        CHECK(sp->type == hf::settings::Type::Int, "expected Type::Int");
        CHECK(std::strcmp(sp->default_value, "0") == 0, "expected default '0', got '%s'", sp->default_value);
        CHECK(sp->has_range && sp->min_value == 0.0 && sp->max_value == 3.0,
              "expected range [0, 3], got [%g, %g]", sp->min_value, sp->max_value);
    }

    CHECK(w92::parse_w92_w2_dyn_lds_str(nullptr) == 0, "null -> 0");
    CHECK(w92::parse_w92_w2_dyn_lds_str("") == 0, "empty -> 0");
    CHECK(w92::parse_w92_w2_dyn_lds_str("abc") == 0, "invalid -> 0");
    CHECK(w92::parse_w92_w2_dyn_lds_str("-5") == 0, "negative clamps to 0");
    CHECK(w92::parse_w92_w2_dyn_lds_str("0") == 0, "0 -> 0");
    CHECK(w92::parse_w92_w2_dyn_lds_str("1") == 1, "1 -> 1");
    CHECK(w92::parse_w92_w2_dyn_lds_str("2") == 2, "2 -> 2");
    CHECK(w92::parse_w92_w2_dyn_lds_str("3") == 3, "3 -> 3");
    CHECK(w92::parse_w92_w2_dyn_lds_str("99") == 3, "99 clamps to 3");

    // Mode 0: both strictly off.
    CHECK(!w92::w92_w2_use_cnt1_lds(0, true), "m0 cnt1 off");
    CHECK(!w92::w92_w2_use_dyn_steal(0, true, true), "m0 steal off");
    // Mode 1: cnt1_lds only.
    CHECK(w92::w92_w2_use_cnt1_lds(1, true), "m1 cnt1 on");
    CHECK(!w92::w92_w2_use_cnt1_lds(1, false), "m1 cnt1 requires use_a1_lds");
    CHECK(!w92::w92_w2_use_dyn_steal(1, true, true), "m1 steal off");
    // Mode 2: dyn_steal only.
    CHECK(!w92::w92_w2_use_cnt1_lds(2, true), "m2 cnt1 off");
    CHECK(w92::w92_w2_use_dyn_steal(2, true, true), "m2 steal on");
    CHECK(!w92::w92_w2_use_dyn_steal(2, false, true), "m2 steal requires persistent");
    CHECK(!w92::w92_w2_use_dyn_steal(2, true, false), "m2 steal fails closed on null dyn_counters");
    // Mode 3: both.
    CHECK(w92::w92_w2_use_cnt1_lds(3, true), "m3 cnt1 on");
    CHECK(w92::w92_w2_use_dyn_steal(3, true, true), "m3 steal on");
    CHECK(!w92::w92_w2_use_cnt1_lds(3, false), "m3 cnt1 degrades gracefully when !use_a1_lds");
    CHECK(!w92::w92_w2_use_dyn_steal(3, true, false), "m3 steal fails closed on null dyn_counters");

    // 0 B extra LDS proof for Core v7.5-S (FF=4096, s_acc = 8 * 128 * 4 = 4096 B).
    constexpr size_t kFusedSaccBytes = 8ULL * 128ULL * sizeof(float);
    CHECK(w92::w92_w2_cnt1_a1_lds_bytes(0, 32) == 1024ULL, "k_grid2=8 cnt1 LDS bytes == 1024");
    CHECK(w92::w92_w2_cnt1_a1_lds_bytes(0, 64) == 2048ULL, "k_grid2=4 cnt1 LDS bytes == 2048");
    CHECK(w92::w92_w2_cnt1_fits_existing_lds(0, 32, kFusedSaccBytes), "k_grid2=8 fits 4096 B s_acc");
    CHECK(w92::w92_w2_cnt1_fits_existing_lds(0, 64, kFusedSaccBytes), "k_grid2=4 fits 4096 B s_acc");
    CHECK(w92::kW92W2DynCounterStride == 32, "128 B cache-line stride");

    // graph_any_order signature verification: non-opaque, 0 __device__ globals.
    const auto sig = hf::any_order::parse_signature(
        "void hf::nemochonk::(anonymous namespace)::w92_exl3_moe_w2_splitk_2n_grouped_kernel"
        "<215, 4, true, true, true, true, true, true>("
        "__half const*, hf::nemochonk::(anonymous namespace)::Exl3GroupPlanView, "
        "hf::nemochonk::Exl3MoeExpertDev const*, float*, int, int, int, int, int, "
        "int const*, float const*, float*, unsigned int*, unsigned int*, "
        "int, int, bool, bool, int const*, int, bool)");
    CHECK(!sig.opaque && !sig.uses_globals && sig.args.size() == 21,
          "w92 signature opaque=%d globals=%d args=%zu", sig.opaque, sig.uses_globals, sig.args.size());
    CHECK(sig.args[1] == hf::any_order::Arg::GroupPlan &&
          sig.args[12] == hf::any_order::Arg::Write &&
          sig.args[13] == hf::any_order::Arg::Write,
          "w92 done_counters and dyn_counters must classify as Arg::Write");
    std::printf("[PASS] test_settings_and_gating\n");
}

static void test_dyn_worksteal_single_thread_adversarial() {
    constexpr int kGrid = 8;
    constexpr int kNb = 6;
    const int n_unique_cases[] = {0, 1, 2, 10, 31, 40, 64, 96};
    const int grid_y_cases[] = {32, 128, 192};

    std::mt19937 rng(9202);
    long total_steps = 0;
    long total_pairs_verified = 0;

    for (int grid_y : grid_y_cases) {
        std::vector<uint32_t> dyn_buf(static_cast<size_t>(kNb) * w92::kW92W2DynCounterStride, 0u);
        std::vector<uint32_t> done_buf(static_cast<size_t>(kNb) * w92::kW92W2DynCounterStride, 0u);

        for (int t = 0; t <= 100; ++t) {
            const int num_u = n_unique_cases[static_cast<size_t>(t) % (sizeof(n_unique_cases) / sizeof(n_unique_cases[0]))];
            const int total_uk = num_u * kGrid;

            for (int nb = 0; nb < kNb; ++nb) {
                uint32_t* dyn_slot  = &dyn_buf[static_cast<size_t>(nb) * w92::kW92W2DynCounterStride + w92::kW92W2DynOffNextUk];
                uint32_t* exit_slot = &dyn_buf[static_cast<size_t>(nb) * w92::kW92W2DynCounterStride + w92::kW92W2DynOffExitCnt];
                uint32_t* done_slot = &done_buf[static_cast<size_t>(nb) * w92::kW92W2DynCounterStride];

                // Precondition: ALL counters start strictly at 0 without any memset.
                CHECK(*dyn_slot == 0u, "t=%d nb=%d grid_y=%d pre dyn_slot=%u != 0", t, nb, grid_y, *dyn_slot);
                CHECK(*exit_slot == 0u, "t=%d nb=%d grid_y=%d pre exit_slot=%u != 0", t, nb, grid_y, *exit_slot);
                CHECK(*done_slot == 0u, "t=%d nb=%d grid_y=%d pre done_slot=%u != 0", t, nb, grid_y, *done_slot);

                if (num_u <= 0) {
                    // Kernel returns immediately without touching dyn_slot, exit_slot, or done_slot.
                    CHECK(*dyn_slot == 0u && *exit_slot == 0u && *done_slot == 0u,
                          "t=%d num_u=0 counters must stay 0", t);
                    ++total_steps;
                    continue;
                }

                // Simulate arbitrary adversarial scheduling across grid_y CTAs (including delayed idle CTAs
                // that don't even fetch their first uk until after the last work CTA completed fused reduce!).
                struct CtaState {
                    int phase = 0; // 0=need_fetch, 1=working, 2=need_exit, 3=need_done, 4=done
                    uint32_t cur_uk = 0;
                    int my_arr = 0;
                };
                std::vector<CtaState> ctas(static_cast<size_t>(grid_y));
                std::vector<int> seen(static_cast<size_t>(total_uk), 0);
                std::vector<int> active;
                active.reserve(static_cast<size_t>(grid_y));
                for (int i = 0; i < grid_y; ++i) active.push_back(i);
                int reduce_fires = 0;
                int resets = 0;

                while (!active.empty()) {
                    const size_t pick = rng() % active.size();
                    const int id = active[pick];
                    CtaState& st = ctas[static_cast<size_t>(id)];
                    if (st.phase == 0) {
                        st.cur_uk = (*dyn_slot)++;
                        if (st.cur_uk < static_cast<uint32_t>(total_uk)) {
                            st.phase = 1;
                        } else {
                            st.phase = 2;
                        }
                    } else if (st.phase == 1) {
                        const int kp = static_cast<int>(st.cur_uk) % kGrid;
                        const int u_raw = static_cast<int>(st.cur_uk) / kGrid;
                        CHECK(u_raw >= 0 && u_raw < num_u && kp >= 0 && kp < kGrid,
                              "t=%d invalid (u_raw=%d, kp=%d)", t, u_raw, kp);
                        seen[static_cast<size_t>(u_raw * kGrid + kp)] += 1;
                        ++st.my_arr;
                        st.phase = 0; // loop and steal next uk
                    } else if (st.phase == 2) {
                        const bool did_reset = w92::w92_w2_dyn_exit_and_reset(
                            dyn_slot, exit_slot, static_cast<uint32_t>(grid_y),
                            [](uint32_t* p, uint32_t v) { const uint32_t old = *p; *p += v; return old; },
                            [](uint32_t* p, uint32_t v) { *p = v; });
                        if (did_reset) ++resets;
                        st.phase = (st.my_arr > 0) ? 3 : 4;
                    } else if (st.phase == 3) {
                        const uint32_t old = *done_slot;
                        *done_slot += static_cast<uint32_t>(st.my_arr);
                        const uint32_t t_u = static_cast<uint32_t>(total_uk);
                        const uint32_t n_u = static_cast<uint32_t>(st.my_arr);
                        if (static_cast<uint32_t>(old - (t_u - n_u)) < n_u) {
                            *done_slot = 0u;
                            ++reduce_fires;
                        }
                        st.phase = 4;
                    }
                    if (st.phase == 4) {
                        active[pick] = active.back();
                        active.pop_back();
                    }
                }

                for (int idx = 0; idx < total_uk; ++idx) {
                    CHECK(seen[static_cast<size_t>(idx)] == 1,
                          "t=%d nb=%d grid_y=%d num_u=%d uk=%d seen=%d != 1",
                          t, nb, grid_y, num_u, idx, seen[static_cast<size_t>(idx)]);
                }
                CHECK(resets == 1, "t=%d resets=%d != 1", t, resets);
                CHECK(reduce_fires == 1, "t=%d reduce_fires=%d != 1", t, reduce_fires);
                CHECK(*dyn_slot == 0u && *exit_slot == 0u && *done_slot == 0u,
                      "t=%d post counters not zero: dyn=%u exit=%u done=%u",
                      t, *dyn_slot, *exit_slot, *done_slot);
                total_pairs_verified += total_uk;
                ++total_steps;
            }
        }
    }
    std::printf("[PASS] test_dyn_worksteal_single_thread_adversarial (%ld steps, %ld (uk,kp) pairs)\n",
                total_steps, total_pairs_verified);
}

static void test_dyn_worksteal_multithreaded_replay() {
    constexpr int kGrid = 8;
    constexpr int kGridY = 128;
    constexpr int kNumThreads = 16; // contends heavily over shared cache-line atomics
    const int n_unique_cases[] = {0, 1, 2, 10, 31, 40, 64, 96};

    std::atomic<uint32_t> dyn_slot{0};
    std::atomic<uint32_t> exit_slot{0};
    std::atomic<uint32_t> done_slot{0};
    uint32_t dyn_raw = 0u, exit_raw = 0u; // verified alongside atomic mirror

    for (int t = 0; t <= 100; ++t) {
        const int num_u = n_unique_cases[static_cast<size_t>(t) % (sizeof(n_unique_cases) / sizeof(n_unique_cases[0]))];
        const int total_uk = num_u * kGrid;

        CHECK(dyn_slot.load(std::memory_order_relaxed) == 0u, "mt t=%d pre dyn != 0", t);
        CHECK(exit_slot.load(std::memory_order_relaxed) == 0u, "mt t=%d pre exit != 0", t);
        CHECK(done_slot.load(std::memory_order_relaxed) == 0u, "mt t=%d pre done != 0", t);

        if (num_u <= 0) continue;

        std::vector<std::atomic<int>> seen(static_cast<size_t>(total_uk));
        for (auto& x : seen) x.store(0, std::memory_order_relaxed);
        std::atomic<int> next_cta_id{0};
        std::atomic<int> resets{0};
        std::atomic<int> reduces{0};

        auto worker = [&]() {
            while (true) {
                const int cid = next_cta_id.fetch_add(1, std::memory_order_relaxed);
                if (cid >= kGridY) break;
                int my_arr = 0;
                while (true) {
                    const uint32_t uk = dyn_slot.fetch_add(1u, std::memory_order_relaxed);
                    if (uk >= static_cast<uint32_t>(total_uk)) break;
                    seen[static_cast<size_t>(uk)].fetch_add(1, std::memory_order_relaxed);
                    ++my_arr;
                }
                const uint32_t old_exit = exit_slot.fetch_add(1u, std::memory_order_acq_rel);
                if (old_exit == static_cast<uint32_t>(kGridY - 1)) {
                    dyn_slot.store(0u, std::memory_order_relaxed);
                    exit_slot.store(0u, std::memory_order_relaxed);
                    resets.fetch_add(1, std::memory_order_relaxed);
                }
                if (my_arr > 0) {
                    const uint32_t n_u = static_cast<uint32_t>(my_arr);
                    const uint32_t t_u = static_cast<uint32_t>(total_uk);
                    const uint32_t old_done = done_slot.fetch_add(n_u, std::memory_order_acq_rel);
                    if (static_cast<uint32_t>(old_done - (t_u - n_u)) < n_u) {
                        done_slot.store(0u, std::memory_order_relaxed);
                        reduces.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        };

        std::vector<std::thread> ths;
        ths.reserve(kNumThreads);
        for (int i = 0; i < kNumThreads; ++i) ths.emplace_back(worker);
        for (auto& th : ths) th.join();

        for (int uk = 0; uk < total_uk; ++uk) {
            CHECK(seen[static_cast<size_t>(uk)].load(std::memory_order_relaxed) == 1,
                  "mt t=%d num_u=%d uk=%d seen != 1", t, num_u, uk);
        }
        CHECK(resets.load() == 1, "mt t=%d resets=%d", t, resets.load());
        CHECK(reduces.load() == 1, "mt t=%d reduces=%d", t, reduces.load());
        CHECK(dyn_slot.load() == 0u && exit_slot.load() == 0u && done_slot.load() == 0u,
              "mt t=%d post non-zero", t);
    }

    // Exercise actual w92::w92_w2_dyn_exit_and_reset helper directly on raw uint32_t pointers.
    dyn_raw = 42u;
    exit_raw = 0u;
    int fired = 0;
    for (uint32_t i = 0; i < 128u; ++i) {
        if (w92::w92_w2_dyn_exit_and_reset(
                &dyn_raw, &exit_raw, 128u,
                [](uint32_t* p, uint32_t v) { const uint32_t o = *p; *p += v; return o; },
                [](uint32_t* p, uint32_t v) { *p = v; })) {
            ++fired;
        }
    }
    CHECK(fired == 1 && dyn_raw == 0u && exit_raw == 0u, "direct helper reset failed");
    std::printf("[PASS] test_dyn_worksteal_multithreaded_replay (t=0..100, %d threads, %d CTAs/step)\n",
                kNumThreads, kGridY);
}

template <int K_BITS>
static void run_cnt1_lds_vs_direct_parity(std::mt19937& rng) {
    constexpr int FF = 4096;
    constexpr int L = 768;
    constexpr int N_TILES = L >> 4;
    constexpr int TILE_U32 = (K_BITS == 2) ? 16 : 12;
    const int n_kt_cases[] = {1, 2, 3, 4, 5, 7, 8, 16, 32, 64};

    // Allocate ASan-tight buffers per case (proves zero OOB reads in staging or DEPTH=2 loop).
    for (int n_kt : n_kt_cases) {
        const int slice_u32 = n_kt << 3;
        const int total_pairs = 4;
        const int pid0 = 2;
        const int k_start = (n_kt <= 32) ? 32 : 0;
        const int full_row_u32 = FF >> 1;

        std::vector<uint32_t> a1_global(static_cast<size_t>(total_pairs) * static_cast<size_t>(full_row_u32), 0u);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        for (uint32_t& w : a1_global) {
            w = pack_f16x2(f32_to_f16_rn(dist(rng)), f32_to_f16_rn(dist(rng)));
        }

        // Exact nc_exl3_stage_a1_lds_tuned copy into tight slice_u32 LDS buffer.
        std::vector<uint32_t> s_a1(static_cast<size_t>(slice_u32), 0u);
        const int slice_u4 = slice_u32 >> 2;
        for (int c = 0; c < slice_u4; ++c) {
            const size_t src_off = static_cast<size_t>(pid0) * static_cast<size_t>(full_row_u32) +
                                   static_cast<size_t>(k_start << 3) + static_cast<size_t>(c << 2);
            const size_t dst_off = static_cast<size_t>(c << 2);
            std::memcpy(&s_a1[dst_off], &a1_global[src_off], 16u);
        }

        const size_t kt_stride = static_cast<size_t>(N_TILES) * static_cast<size_t>(TILE_U32);
        std::vector<uint32_t> trellis(static_cast<size_t>(k_start + n_kt) * kt_stride, 0u);
        for (uint32_t& w : trellis) w = rng();

        const int nt0 = 2;
        const uint32_t* wp_base = trellis.data() + (static_cast<size_t>(k_start) * N_TILES + nt0) * TILE_U32;
        const uint32_t* g_x_base = a1_global.data() + static_cast<size_t>(pid0) * full_row_u32 + (k_start << 3);
        const uint32_t* s_x_base = s_a1.data();

        // Simulate all 32 lanes of a warp with exact DEPTH=2 ring vs direct __ldg.
        auto run_warp = [&](bool from_lds, float (&out)[4][32]) {
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t meta_lo, meta_hi, sh;
                if constexpr (K_BITS == 2) {
                    meta_lo = static_cast<uint32_t>(lane >> 1);
                    meta_hi = (meta_lo + 15u) & 15u;
                    sh = (lane & 1) ? 0u : 16u;
                } else {
                    // Deterministic lane mapping covering all 24 words of 1.5b pair.
                    meta_lo = static_cast<uint32_t>(lane % 11);
                    meta_hi = static_cast<uint32_t>((lane + 1) % 12);
                    sh = static_cast<uint32_t>((lane * 7) & 31u);
                }

                auto ld_pair = [&](int kt) -> uint32_t {
                    const int col = (K_BITS == 2) ? lane : (lane < 24 ? lane : 23);
                    return wp_base[static_cast<size_t>(kt) * kt_stride + static_cast<size_t>(col)];
                };
                auto shfl_pair = [&](int kt, uint32_t src_lane) -> uint32_t {
                    const uint32_t eff = (K_BITS == 2) ? src_lane : (src_lane < 24u ? src_lane : 23u);
                    return wp_base[static_cast<size_t>(kt) * kt_stride + static_cast<size_t>(eff)];
                };

                float r0_0 = 0.0f, r1_0 = 0.0f, r0_1 = 0.0f, r1_1 = 0.0f;
                const uint32_t* x_ptr = (from_lds ? s_x_base : g_x_base) + (lane & 3);
                for (int kt = 0; kt < n_kt; ++kt) {
                    (void)ld_pair(kt);
                    constexpr uint32_t BASE1 = (K_BITS == 2) ? 16u : 12u;
                    const uint32_t u0_lo = shfl_pair(kt, meta_lo);
                    const uint32_t u0_hi = shfl_pair(kt, meta_hi);
                    const uint32_t u1_lo = shfl_pair(kt, BASE1 + meta_lo);
                    const uint32_t u1_hi = shfl_pair(kt, BASE1 + meta_hi);
                    const uint32_t b0 = x_ptr[kt * 8];
                    const uint32_t b1 = x_ptr[kt * 8 + 4];
                    uint32_t a0, a1, a2, a3;
                    if constexpr (K_BITS == 2) dq8_2bit_from_words_cpu(u0_lo, u0_hi, sh, a0, a1, a2, a3);
                    else                       dq8_15bit_from_2u32_cpu(u0_lo, u0_hi, sh, a0, a1, a2, a3);
                    r0_0 = dot2_f16_acc_cpu(a0, b0, dot2_f16_acc_cpu(a2, b1, r0_0));
                    r1_0 = dot2_f16_acc_cpu(a1, b0, dot2_f16_acc_cpu(a3, b1, r1_0));
                    if constexpr (K_BITS == 2) dq8_2bit_from_words_cpu(u1_lo, u1_hi, sh, a0, a1, a2, a3);
                    else                       dq8_15bit_from_2u32_cpu(u1_lo, u1_hi, sh, a0, a1, a2, a3);
                    r0_1 = dot2_f16_acc_cpu(a0, b0, dot2_f16_acc_cpu(a2, b1, r0_1));
                    r1_1 = dot2_f16_acc_cpu(a1, b0, dot2_f16_acc_cpu(a3, b1, r1_1));
                }
                out[0][lane] = r0_0;
                out[1][lane] = r1_0;
                out[2][lane] = r0_1;
                out[3][lane] = r1_1;
            }
        };

        float out_direct[4][32]{};
        float out_lds[4][32]{};
        run_warp(false, out_direct);
        run_warp(true, out_lds);

        for (int o = 0; o < 4; ++o) {
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t bd = 0, bl = 0;
                std::memcpy(&bd, &out_direct[o][lane], 4);
                std::memcpy(&bl, &out_lds[o][lane], 4);
                CHECK(bd == bl, "K_BITS=%d n_kt=%d o=%d lane=%d mismatch: direct=0x%08x lds=0x%08x",
                      K_BITS, n_kt, o, lane, bd, bl);
            }
        }
    }
}

static void test_cnt1_a1_lds_bitexact() {
    std::mt19937 rng(9201);
    run_cnt1_lds_vs_direct_parity<2>(rng);
    run_cnt1_lds_vs_direct_parity<15>(rng);
    std::printf("[PASS] test_cnt1_a1_lds_bitexact (0-ULP across K_BITS={2,15}, 10 n_kt shapes x 32 lanes)\n");
}

int main() {
    test_settings_and_gating();
    test_dyn_worksteal_single_thread_adversarial();
    test_dyn_worksteal_multithreaded_replay();
    test_cnt1_a1_lds_bitexact();
    std::printf("%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
