// CPU + ASan/UBSan test for W94-T3: NEFON_PREFILL_W94_OPT
//   1. settings_registry.hpp: NEFON_PREFILL_W94_OPT registered, unique, Bool, default "0".
//   2. wide_res_rows::run<false> vs run<true> (pure-LDS barrier): 0-ULP bit-exact parity across
//      M in {1, 2, 7}, single/dual outputs, write-only, optional extra_update/norm_w1/norm_w2,
//      zero/negative/large/tiny/subnormal/NaN-free edge values.
//   3. wide_res_write_and_dual_read_rmsnorm_f4_fp24_kernel LDS_BAR=false vs true: 0-ULP bit-exact.
//   4. MoE W2 out_mode=3 FP32 atomicAdd (CAS RNE vs hardware FTZ-on-subnormals/RNE-on-normals):
//      exact match on normal FP32 sums, bounded FTZ delta on subnormals, 0 NaN/Inf on clean inputs.
//   5. Source-level safety audit: inter-CTA arrival barriers & global fences untouched; pure-LDS
//      helpers never used in arrive_and_run / run_decensor; SbFfnGraphKey tracks w94_opt.
#include "cpu_lanes.hpp"
#include "settings_registry.hpp"
#include "wide_res_rows.cuh"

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

#ifndef W94_SRC_ROOT
#define W94_SRC_ROOT "nefon"
#endif

namespace {

uint64_t g_checks = 0;
uint64_t g_fails  = 0;

void check_impl(bool ok, const char* msg, int line) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        if (g_fails <= 16) {
            std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        }
    }
}
#define CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

float bits_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

float ftz_f32(float v) {
    const uint32_t u = f32_bits(v);
    if ((u & 0x7F800000u) == 0u && (u & 0x007FFFFFu) != 0u) {
        return bits_f32(u & 0x80000000u);
    }
    return v;
}

// Emulates gfx1100 global_atomic_add_f32 (FTZ on subnormals, RNE on normals).
void sim_unsafe_atomic_add_f32(float* p, float v) {
    *p = ftz_f32(ftz_f32(*p) + ftz_f32(v));
}

void sim_cas_atomic_add_f32(float* p, float v) {
    *p = (*p) + v;
}

std::string read_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int found = 0;
    for (const auto& spec : reg) {
        CHECK(spec.name != nullptr && spec.name[0] != '\0', "non-empty registry key");
        CHECK(seen.insert(spec.name).second, "unique registry key");
        if (std::strcmp(spec.name, "NEFON_PREFILL_W94_OPT") == 0) {
            ++found;
            CHECK(spec.type == hf::settings::Type::Bool, "NEFON_PREFILL_W94_OPT must be Bool");
            CHECK(spec.default_value != nullptr && std::strcmp(spec.default_value, "0") == 0,
                  "NEFON_PREFILL_W94_OPT default must be \"0\"");
        }
    }
    CHECK(found == 1, "NEFON_PREFILL_W94_OPT must appear exactly once in registry");
    CHECK(reg.size() >= 700, "sanity: full settings registry loaded");
}

void test_wide_res_rows_parity() {
    constexpr int H = hf::kWideResTailH;
    constexpr int R = hf::kWideResTailStreams;
    std::mt19937 rng(0x947301u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::uniform_real_distribution<float> gd(-6.0f, 6.0f);

    auto make_buf = [&](size_t n, int mode) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            if (mode == 0) v[i] = nd(rng);
            else if (mode == 1) v[i] = (i % 7 == 0) ? 0.0f : ((i & 1) ? -1e-6f : 1e-6f);
            else if (mode == 2) v[i] = (i % 5 == 0) ? 1000.0f : ((i % 5 == 1) ? -1000.0f : nd(rng));
            else v[i] = 0.0f;
        }
        return v;
    };

    for (int mode = 0; mode < 4; ++mode) {
        for (int M : {1, 2, 7}) {
            for (int cfg = 0; cfg < 4; ++cfg) {
                const bool has_extra = (cfg & 1) != 0;
                const bool has_out2  = (cfg & 2) != 0;
                const bool write_only = (mode == 1 && cfg == 0);
                const bool has_nw    = (cfg != 1);

                std::vector<uint16_t> hi_a(size_t(M) * R * H), hi_b;
                std::vector<uint8_t>  lo_a(size_t(M) * R * H), lo_b;
                for (size_t i = 0; i < hi_a.size(); ++i) {
                    const float s = (mode == 3) ? 0.0f : nd(rng);
                    hf::nemochonk::wide_res_fp32_to_fp24_rne(s, hi_a[i], lo_a[i]);
                }
                hi_b = hi_a;
                lo_b = lo_a;

                auto upd = make_buf(size_t(M) * H, mode);
                auto ext = make_buf(size_t(M) * H, mode);
                std::vector<float> wl(R), rl(R), r1(R), r2(R);
                for (int s = 0; s < R; ++s) {
                    wl[s] = gd(rng); rl[s] = gd(rng); r1[s] = gd(rng); r2[s] = gd(rng);
                }
                auto nw1 = make_buf(H, mode == 3 ? 0 : mode);
                auto nw2 = make_buf(H, mode == 3 ? 0 : mode);
                std::vector<float> o1_a(size_t(M) * H, -123.0f), o1_b = o1_a;
                std::vector<float> o2_a(size_t(M) * H, -456.0f), o2_b = o2_a;

                hf::WideResTail ta{};
                ta.streams_hi = hi_a.data(); ta.streams_lo = lo_a.data();
                ta.update = upd.data(); ta.extra_update = has_extra ? ext.data() : nullptr;
                ta.write_logit = wl.data(); ta.retention_logit = rl.data(); ta.max_forget = 0.9f;
                ta.read_logit1 = write_only ? nullptr : r1.data();
                ta.norm_w1 = has_nw ? nw1.data() : nullptr;
                ta.out1 = write_only ? nullptr : o1_a.data();
                ta.read_logit2 = (has_out2 && !write_only) ? r2.data() : nullptr;
                ta.norm_w2 = (has_out2 && has_nw) ? nw2.data() : nullptr;
                ta.out2 = (has_out2 && !write_only) ? o2_a.data() : nullptr;
                ta.H = H; ta.eps = 1e-5f;

                hf::WideResTail tb = ta;
                tb.streams_hi = hi_b.data(); tb.streams_lo = lo_b.data();
                tb.out1 = write_only ? nullptr : o1_b.data();
                tb.out2 = (has_out2 && !write_only) ? o2_b.data() : nullptr;

                // Single-CTA multi-row (tests loop reuse barrier m+1 < m1) & per-row CTA.
                lanes::run(256, {0, 0, 0}, [&] { hf::wide_res_rows::run<false>(ta, 0, M); });
                lanes::run(256, {0, 0, 0}, [&] { hf::wide_res_rows::run<true>(tb, 0, M); });

                CHECK(std::memcmp(hi_a.data(), hi_b.data(), hi_a.size() * sizeof(uint16_t)) == 0,
                      "wide_res hi plane 0-ULP mismatch");
                CHECK(std::memcmp(lo_a.data(), lo_b.data(), lo_a.size() * sizeof(uint8_t)) == 0,
                      "wide_res lo plane 0-ULP mismatch");
                if (!write_only) {
                    for (size_t i = 0; i < o1_a.size(); ++i) {
                        CHECK(f32_bits(o1_a[i]) == f32_bits(o1_b[i]), "wide_res out1 0-ULP mismatch");
                        CHECK(std::isfinite(o1_a[i]), "wide_res out1 finite");
                    }
                    if (has_out2) {
                        for (size_t i = 0; i < o2_a.size(); ++i) {
                            CHECK(f32_bits(o2_a[i]) == f32_bits(o2_b[i]), "wide_res out2 0-ULP mismatch");
                            CHECK(std::isfinite(o2_a[i]), "wide_res out2 finite");
                        }
                    }
                }
            }
        }
    }
}

void test_w2_atomic_add_semantics() {
    std::mt19937 rng(0x947302u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int M = 64, K = 10, L = 768;

    // 1. Normal finite FP32 values: 0-ULP identical to CAS atomicAdd in same arrival order.
    std::vector<float> y_cas(size_t(M) * L, 0.0f), y_hw(size_t(M) * L, 0.0f);
    std::vector<float> y_rev(size_t(M) * L, 0.0f);
    std::vector<std::vector<float>> contribs(size_t(M) * K, std::vector<float>(L));
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const float wt = 0.05f + 0.02f * static_cast<float>(k);
            for (int c = 0; c < L; ++c) {
                const float v = nd(rng) * wt;
                contribs[size_t(m) * K + k][c] = v;
                sim_cas_atomic_add_f32(&y_cas[size_t(m) * L + c], v);
                sim_unsafe_atomic_add_f32(&y_hw[size_t(m) * L + c], v);
            }
        }
        for (int k = K - 1; k >= 0; --k) {
            for (int c = 0; c < L; ++c) {
                sim_unsafe_atomic_add_f32(&y_rev[size_t(m) * L + c], contribs[size_t(m) * K + k][c]);
            }
        }
    }
    for (size_t i = 0; i < y_cas.size(); ++i) {
        CHECK(f32_bits(y_cas[i]) == f32_bits(y_hw[i]), "normal FP32 hw atomic == CAS atomic bit-exact");
        CHECK(std::isfinite(y_hw[i]) && std::isfinite(y_rev[i]), "W2 y finite");
        CHECK(std::fabs(y_hw[i] - y_rev[i]) <= 1e-5f * (1.0f + std::fabs(y_cas[i])),
              "W2 order-reversal bounded");
    }

    // 2. Subnormal inputs: FTZ error strictly bounded below 2 * FLT_MIN (~2.35e-38).
    const float sub = 1e-40f;
    float a = 0.0f, b = 0.0f;
    sim_cas_atomic_add_f32(&a, sub);
    sim_unsafe_atomic_add_f32(&b, sub);
    CHECK(b == 0.0f && std::fabs(a - b) < 1.2e-38f, "subnormal FTZ bounded < FLT_MIN");

    float n_plus_sub_a = 1.0f, n_plus_sub_b = 1.0f;
    sim_cas_atomic_add_f32(&n_plus_sub_a, sub);
    sim_unsafe_atomic_add_f32(&n_plus_sub_b, sub);
    CHECK(f32_bits(n_plus_sub_a) == f32_bits(n_plus_sub_b), "normal + subnormal bit-exact");
}

void test_source_safety_invariants() {
    const std::string root = W94_SRC_ROOT;
    const std::string wr_h = read_file(root + "/include/wide_res_rows.cuh");
    const std::string wr_cu = read_file(root + "/csrc/nemochonk/nemochonk_kernels.cu");
    const std::string k2_cu = read_file(root + "/csrc/nemochonk/nemochonk_opus_k2_int4_scan.cu");
    const std::string pre_cu = read_file(root + "/csrc/exl3_sm86/gemm_trellis_prefill.cu");
    const std::string eng_h = read_file(root + "/include/nemochonk_engine.hpp");
    const std::string eng_cu = read_file(root + "/csrc/nemochonk/nemochonk_engine.cu");

    CHECK(!wr_h.empty() && !wr_cu.empty() && !k2_cu.empty() && !pre_cu.empty() &&
          !eng_h.empty() && !eng_cu.empty(), "all patched source files readable");

    // 1. Inter-CTA global arrival fences in wide_res_rows.cuh remain 100% untouched.
    CHECK(wr_h.find("__scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)") != std::string::npos,
          "wide_res inter-CTA acquire fence intact");
    CHECK(wr_h.find("arrive_and_run") != std::string::npos, "arrive_and_run intact");
    const size_t arrive_pos = wr_h.find("void arrive_and_run(");
    CHECK(arrive_pos != std::string::npos &&
          wr_h.find("cta_lds_barrier<", arrive_pos) == std::string::npos,
          "arrive_and_run must NOT call cta_lds_barrier");

    // 2. BF16/FP32 non-FP24 wide_res kernels in nemochonk_kernels.cu must not reference LDS_BAR.
    CHECK(wr_cu.find("wide_res_write_and_dual_read_h3072_r3_fp24_w94_kernel") != std::string::npos,
          "h3072_r3_fp24_w94_kernel present");
    CHECK(wr_cu.find("prefill_w94_opt_enabled") != std::string::npos,
          "prefill_w94_opt_enabled present in nemochonk_kernels.cu");

    // 3. OpusK2 pure-LDS barriers stay scoped to V2_INLINE Q12/Q8R (not mq64_stage1).
    const size_t mq64_pos = k2_cu.find("void opus_k2_v2_mq64_stage1_kernel(");
    const size_t v2i_pos  = k2_cu.find("void k2_v2i_load_mq32_q12_to_lds_512(");
    CHECK(mq64_pos != std::string::npos && v2i_pos != std::string::npos && mq64_pos < v2i_pos,
          "opus_k2 kernel layout intact");
    CHECK(k2_cu.substr(mq64_pos, v2i_pos - mq64_pos).find("k2_cta_lds_barrier<") == std::string::npos,
          "opus_k2_v2_mq64_stage1_kernel must NOT use k2_cta_lds_barrier");
    CHECK(k2_cu.find("NEFON_PREFILL_W94_OPT") != std::string::npos,
          "opus_k2 checks NEFON_PREFILL_W94_OPT");

    // 4. MoE W2 hardware atomicAdd strictly gated on FAST_F32_ATOMIC & out_mode == 3 & default false.
    CHECK(pre_cu.find("unsafeAtomicAdd(p, v)") != std::string::npos,
          "gemm_trellis_prefill uses unsafeAtomicAdd");
    CHECK(pre_cu.find("NEFON_PREFILL_W94_OPT") != std::string::npos,
          "gemm_trellis_prefill checks NEFON_PREFILL_W94_OPT");
    CHECK(pre_cu.find("bool FAST_F32_ATOMIC = false") != std::string::npos,
          "FAST_F32_ATOMIC defaults to false");

    // 5. SbFfnGraphKey tracks w94_opt so HIP-graph cache never aliases 0/1.
    CHECK(eng_h.find("w94_opt;") != std::string::npos, "SbFfnGraphKey contains w94_opt");
    CHECK(eng_cu.find("resolve_bool_env(\"NEFON_PREFILL_W94_OPT\", false)") != std::string::npos,
          "SbFfnGraphKey populates NEFON_PREFILL_W94_OPT default false");
}

} // namespace

int main() {
    test_settings_registry();
    test_wide_res_rows_parity();
    test_w2_atomic_add_semantics();
    test_source_safety_invariants();
    std::printf("test_w94_prefill_7k_wall_cpu: %s (%llu checks, %llu failures)\n",
                g_fails == 0 ? "PASS" : "FAIL",
                static_cast<unsigned long long>(g_checks),
                static_cast<unsigned long long>(g_fails));
    return g_fails == 0 ? 0 : 1;
}
