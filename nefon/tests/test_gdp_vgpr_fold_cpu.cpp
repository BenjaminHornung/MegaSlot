// ============================================================================
// W4D-2: K3 GDP-Left-Fold — pure-CPU + ASan/UBSan bit-exactness test
// ============================================================================
// Validates the CPU reference implementation (nemochonk_gdp_vgpr_fold.cuh,
// a bit-exact port of Opus Paket #3's k3_gdp_fold.cl math + cpu_shim semantics)
// and the NEFON_GDP_VGPR_FOLD opt-in toggle.
//
// Reproduces Paket #3's K3 bit-exactness protocol (src/31_kernel_numerics.py
// :: k3()): over all accepted-prefix lengths a = 0..32, the fold result must
// be independent of how tokens are split across launches (mc/m decomposition).
// Paket #3 reported 0 deviating words out of 8,515,584; this test asserts the
// same count on the CPU reference.
//
// Build & run (offline, no GPU):
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
//     -I /mnt/c/AI/pr-worktrees/feat-nemochonk/nefon/include \
//     /mnt/c/AI/pr-worktrees/feat-nemochonk/nefon/tests/test_gdp_vgpr_fold_cpu.cpp \
//     -o /tmp/test_gdp_vgpr_fold_asan -lpthread && /tmp/test_gdp_vgpr_fold_asan
//
// Output: "SUMMARY: passed=<n> failed=<n>"; non-zero exit on any failure.
// ============================================================================

#include "nemochonk_gdp_vgpr_fold.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace hf::nemochonk;

namespace {

int g_passed = 0;
int g_failed = 0;

void check_true(bool cond, const char* msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

// --- direct env helpers (for precedence tests where MEGASLOT_ and NEFON_
//     must hold different values simultaneously) ---
void set_env_direct(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}
void unset_env_direct(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

// ============================================================================
// Test 1: toggle / env / default-off behavior
// ============================================================================
void test_toggle() {
    // Default off: both spellings unset.
    unset_env_direct("MEGASLOT_GDP_VGPR_FOLD");
    unset_env_direct("NEFON_GDP_VGPR_FOLD");
    check_true(!gdp_vgpr_fold_enabled(), "default (unset) must be OFF");

    // NEFON_ legacy spelling.
    set_env_direct("NEFON_GDP_VGPR_FOLD", "1");
    check_true(gdp_vgpr_fold_enabled(), "NEFON_GDP_VGPR_FOLD=1 must be ON");
    set_env_direct("NEFON_GDP_VGPR_FOLD", "0");
    check_true(!gdp_vgpr_fold_enabled(), "NEFON_GDP_VGPR_FOLD=0 must be OFF");
    set_env_direct("NEFON_GDP_VGPR_FOLD", "yes");
    check_true(gdp_vgpr_fold_enabled(), "NEFON_GDP_VGPR_FOLD=yes must be ON");
    set_env_direct("NEFON_GDP_VGPR_FOLD", "true");
    check_true(gdp_vgpr_fold_enabled(), "NEFON_GDP_VGPR_FOLD=true must be ON");
    set_env_direct("NEFON_GDP_VGPR_FOLD", "");
    check_true(!gdp_vgpr_fold_enabled(), "NEFON_GDP_VGPR_FOLD='' must be OFF");
    set_env_direct("NEFON_GDP_VGPR_FOLD", "2");
    check_true(!gdp_vgpr_fold_enabled(), "NEFON_GDP_VGPR_FOLD=2 must be OFF (only 1/y/t accepted)");
    unset_env_direct("NEFON_GDP_VGPR_FOLD");

    // MEGASLOT_ primary spelling.
    set_env_direct("MEGASLOT_GDP_VGPR_FOLD", "1");
    check_true(gdp_vgpr_fold_enabled(), "MEGASLOT_GDP_VGPR_FOLD=1 must be ON");
    unset_env_direct("MEGASLOT_GDP_VGPR_FOLD");

    // Precedence: MEGASLOT_ wins over NEFON_ when both are set.
    set_env_direct("NEFON_GDP_VGPR_FOLD", "1");
    set_env_direct("MEGASLOT_GDP_VGPR_FOLD", "0");
    check_true(!gdp_vgpr_fold_enabled(), "MEGASLOT=0 must override NEFON=1");
    set_env_direct("NEFON_GDP_VGPR_FOLD", "0");
    set_env_direct("MEGASLOT_GDP_VGPR_FOLD", "1");
    check_true(gdp_vgpr_fold_enabled(), "MEGASLOT=1 must override NEFON=0");
    unset_env_direct("MEGASLOT_GDP_VGPR_FOLD");
    unset_env_direct("NEFON_GDP_VGPR_FOLD");

    // parse helper unit checks.
    check_true(!parse_gdp_vgpr_fold_env(nullptr), "parse(nullptr) == false");
    check_true(!parse_gdp_vgpr_fold_env(""), "parse('') == false");
    check_true(parse_gdp_vgpr_fold_env("1"), "parse('1') == true");
    check_true(parse_gdp_vgpr_fold_env("y"), "parse('y') == true");
    check_true(parse_gdp_vgpr_fold_env("T"), "parse('T') == true");
    check_true(!parse_gdp_vgpr_fold_env("0"), "parse('0') == false");
    check_true(!parse_gdp_vgpr_fold_env("no"), "parse('no') == false");

    // Launcher returns false when toggle is off (CPU build: always false).
    std::vector<float> dummy(16, 0.0f);
    check_true(!launch_gdp_vgpr_fold(dummy.data(), dummy.data(), dummy.data(),
                                     dummy.data(), dummy.data(), dummy.data(),
                                     0, 1, nullptr),
               "launcher must return false when toggle is off");
    // Invalid shapes also return false.
    set_env_direct("NEFON_GDP_VGPR_FOLD", "1");
    check_true(!launch_gdp_vgpr_fold(dummy.data(), dummy.data(), dummy.data(),
                                     dummy.data(), dummy.data(), dummy.data(),
                                     0, 0, nullptr),
               "launcher must return false for mc+m==0");
    check_true(!launch_gdp_vgpr_fold(nullptr, dummy.data(), dummy.data(),
                                     dummy.data(), dummy.data(), dummy.data(),
                                     0, 1, nullptr),
               "launcher must return false for null state");
    unset_env_direct("NEFON_GDP_VGPR_FOLD");

    std::printf("[toggle] env/default-off/precedence checks done\n");
}

// ============================================================================
// Test 2: bit-exactness over a = 0..32 (Paket #3 protocol, 8,515,584 words)
// ============================================================================

// Input tensors for the fold, laid out exactly as the kernel expects.
struct FoldInputs {
    int T = 0;
    std::vector<float> K;   // [T][24][3][128]
    std::vector<float> V;   // [T][24][3][64]
    std::vector<float> Q;   // [T][24][128]
    std::vector<float> BG;  // [T][24][4]  {beta0,beta1,beta2,g}
};

constexpr int kT = 40;
constexpr int kHeads = 24;

// Simulates Paket #3's call(S, o, mc, m): runs the CPU reference on the input
// slice starting at token offset o, processing mc+m tokens. S is modified
// in-place (lazy commit at t+1==mc). O receives max(m,1)*24*64 outputs.
void call_ref(const FoldInputs& in, std::vector<float>& S,
              int o, int mc, int m, std::vector<float>& O) {
    const size_t kStride  = size_t(kHeads) * 3u * 128u;
    const size_t vStride  = size_t(kHeads) * 3u * 64u;
    const size_t qStride  = size_t(kHeads) * 128u;
    const size_t bgStride = size_t(kHeads) * 4u;
    O.assign(size_t(m > 0 ? m : 1) * size_t(kHeads) * 64u, 0.0f);
    gdp_vgpr_fold_cpu_reference(
        S.data(),
        in.K.data()  + size_t(o) * kStride,
        in.V.data()  + size_t(o) * vStride,
        in.Q.data()  + size_t(o) * qStride,
        in.BG.data() + size_t(o) * bgStride,
        O.data(),
        uint32_t(mc), uint32_t(m));
}

// Counts 32-bit words that differ between two float buffers.
size_t count_deviating_words(const std::vector<float>& a,
                             const std::vector<float>& b) {
    if (a.size() != b.size()) return a.size() + b.size();
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++bad;
    }
    return bad;
}

void test_bit_exact() {
    std::mt19937 rng(3);  // same seed as Paket #3 src/31_kernel_numerics.py
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni01(0.0f, 1.0f);

    FoldInputs in;
    in.T = kT;
    const size_t nK  = size_t(kT) * kHeads * 3u * 128u;
    const size_t nV  = size_t(kT) * kHeads * 3u * 64u;
    const size_t nQ  = size_t(kT) * kHeads * 128u;
    const size_t nBG = size_t(kT) * kHeads * 4u;
    in.K.resize(nK);
    in.V.resize(nV);
    in.Q.resize(nQ);
    in.BG.resize(nBG);

    // K: unit-norm 128-vectors (matches Paket #3 nz(r.normal(...))).
    for (size_t t = 0; t < size_t(kT); ++t) {
        for (int h = 0; h < kHeads; ++h) {
            for (int j = 0; j < 3; ++j) {
                float* kp = in.K.data() + ((t * kHeads + h) * 3u + j) * 128u;
                float norm2 = 0.0f;
                for (int r = 0; r < 128; ++r) {
                    kp[r] = norm(rng);
                    norm2 += double(kp[r]) * double(kp[r]);
                }
                const float inv = 1.0f / std::sqrt(norm2);
                for (int r = 0; r < 128; ++r) kp[r] *= inv;
            }
        }
    }
    // V, Q: plain normal.
    for (size_t i = 0; i < nV; ++i) in.V[i] = norm(rng);
    for (size_t i = 0; i < nQ; ++i) in.Q[i] = norm(rng);
    // BG: betas ~ U(0,2); g = exp(-softplus(x)), x ~ N(-6, 2)
    // (matches Paket #3: BG[...,:3]=uniform(0,2); BG[...,3]=exp(-log1p(exp(N(-6,2))))).
    std::normal_distribution<float> decay_norm(-6.0f, 2.0f);
    for (size_t t = 0; t < size_t(kT); ++t) {
        for (int h = 0; h < kHeads; ++h) {
            float* bg = in.BG.data() + (t * kHeads + h) * 4u;
            bg[0] = 2.0f * uni01(rng);
            bg[1] = 2.0f * uni01(rng);
            bg[2] = 2.0f * uni01(rng);
            const float x = decay_norm(rng);
            bg[3] = std::exp(-std::log1p(std::exp(x)));
        }
    }
    // S0: [24][4][16][128] normal.
    std::vector<float> S0(kGdpVgprFoldStateElems);
    for (size_t i = 0; i < S0.size(); ++i) S0[i] = norm(rng);

    // --- Online mode: token-by-token with lazy deferred commit ---
    // on[t] = output for token t; st[t] = state after tokens 0..t-1.
    std::vector<float> S = S0;
    std::vector<std::vector<float>> on(kT);
    std::vector<std::vector<float>> st(kT);
    st[0] = S0;
    for (int t = 0; t < kT; ++t) {
        const int mc = (t > 0) ? 1 : 0;
        const int o  = (t > 0) ? (t - 1) : 0;
        std::vector<float> O;
        call_ref(in, S, o, mc, 1, O);
        on[t] = O;  // size 1*24*64
        if (t > 0) st[t] = S;
    }

    // --- Bit-exactness over a = 0..32 ---
    size_t bad = 0;
    size_t tests = 0;
    for (int a = 0; a <= 32; ++a) {
        S = S0;
        // (1) Batch verify: 32 speculative tokens, no commit.
        std::vector<float> O;
        call_ref(in, S, 0, 0, 32, O);
        for (int t = 0; t < 32; ++t) {
            bad += count_deviating_words(
                std::vector<float>(O.begin() + size_t(t) * kHeads * 64u,
                                   O.begin() + size_t(t + 1) * kHeads * 64u),
                on[t]);
        }
        tests += O.size();
        // (2) Lazy commit: accept a tokens, then next batch of 8.
        std::vector<float> O2;
        if (a > 0) {
            call_ref(in, S, 0, a, std::min(8, kT - a), O2);
        } else {
            call_ref(in, S, 0, 0, 8, O2);
        }
        const int m2 = (a > 0) ? std::min(8, kT - a) : 8;
        for (int t = 0; t < m2; ++t) {
            bad += count_deviating_words(
                std::vector<float>(O2.begin() + size_t(t) * kHeads * 64u,
                                   O2.begin() + size_t(t + 1) * kHeads * 64u),
                on[a + t]);
        }
        tests += O2.size();
        // (3) Committed state must match the online run's st[a].
        bad += count_deviating_words(S, st[a]);
        tests += S.size();
    }

    std::printf("[bit-exact] a=0..32: %zu deviating words out of %zu (Paket #3: 0 / 8,515,584)\n",
                bad, tests);
    check_true(tests == 8515584u, "total compared words must be 8,515,584");
    check_true(bad == 0, "bit-exactness: 0 deviating words expected over a=0..32");
}

// ============================================================================
// Test 3: FP64 oracle sanity (online mode vs FP64 reference)
// ============================================================================
// Independent FP64 implementation of the same fold math. The FP32 CPU
// reference should match to within FP32 rounding error (~1e-6 relative).
void test_fp64_oracle() {
    std::mt19937 rng(123);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni01(0.0f, 1.0f);
    std::normal_distribution<float> decay_norm(-6.0f, 2.0f);

    const int T = 16;
    FoldInputs in;
    in.T = T;
    in.K.resize(size_t(T) * kHeads * 3u * 128u);
    in.V.resize(size_t(T) * kHeads * 3u * 64u);
    in.Q.resize(size_t(T) * kHeads * 128u);
    in.BG.resize(size_t(T) * kHeads * 4u);
    for (size_t t = 0; t < size_t(T); ++t) {
        for (int h = 0; h < kHeads; ++h) {
            for (int j = 0; j < 3; ++j) {
                float* kp = in.K.data() + ((t * kHeads + h) * 3u + j) * 128u;
                double n2 = 0.0;
                for (int r = 0; r < 128; ++r) { kp[r] = norm(rng); n2 += double(kp[r]) * double(kp[r]); }
                const float inv = float(1.0 / std::sqrt(n2));
                for (int r = 0; r < 128; ++r) kp[r] *= inv;
            }
        }
    }
    for (size_t i = 0; i < in.V.size(); ++i) in.V[i] = norm(rng);
    for (size_t i = 0; i < in.Q.size(); ++i) in.Q[i] = norm(rng);
    for (size_t t = 0; t < size_t(T); ++t) {
        for (int h = 0; h < kHeads; ++h) {
            float* bg = in.BG.data() + (t * kHeads + h) * 4u;
            bg[0] = 2.0f * uni01(rng); bg[1] = 2.0f * uni01(rng); bg[2] = 2.0f * uni01(rng);
            const float x = decay_norm(rng);
            bg[3] = std::exp(-std::log1p(std::exp(x)));
        }
    }
    std::vector<float> S0(kGdpVgprFoldStateElems);
    for (size_t i = 0; i < S0.size(); ++i) S0[i] = norm(rng);

    // FP32 online run (token-by-token, lazy commit).
    std::vector<float> S = S0;
    std::vector<std::vector<float>> on(T);
    for (int t = 0; t < T; ++t) {
        const int mc = (t > 0) ? 1 : 0;
        const int o  = (t > 0) ? (t - 1) : 0;
        std::vector<float> O;
        call_ref(in, S, o, mc, 1, O);
        on[t] = O;
    }

    // FP64 oracle: state as [h][row][v_idx] double, v_idx = cg*16+col.
    // S0 layout [h][cg][col][row] -> fp64[h][row][cg*16+col].
    std::vector<double> s64(size_t(kHeads) * 128u * 64u);
    for (int h = 0; h < kHeads; ++h)
        for (int cg = 0; cg < 4; ++cg)
            for (int col = 0; col < 16; ++col)
                for (int r = 0; r < 128; ++r)
                    s64[(size_t(h) * 128u + r) * 64u + cg * 16 + col] =
                        double(S0[((size_t(h) * 4u + cg) * 16u + col) * 128u + r]);

    double max_rel = 0.0;
    for (int t = 0; t < T; ++t) {
        // decay
        for (int h = 0; h < kHeads; ++h) {
            const double g = double(in.BG[(size_t(t) * kHeads + h) * 4u + 3u]);
            for (size_t i = size_t(h) * 128u * 64u; i < size_t(h + 1) * 128u * 64u; ++i)
                s64[i] *= g;
        }
        // householder fold
        for (int j = 0; j < 3; ++j) {
            for (int h = 0; h < kHeads; ++h) {
                const double* k64 = nullptr;
                std::vector<double> kd(128);
                for (int r = 0; r < 128; ++r)
                    kd[r] = double(in.K[((size_t(t) * kHeads + h) * 3u + j) * 128u + r]);
                k64 = kd.data();
                const double beta = double(in.BG[(size_t(t) * kHeads + h) * 4u + j]);
                for (int c = 0; c < 64; ++c) {
                    double p = 0.0;
                    for (int r = 0; r < 128; ++r)
                        p += k64[r] * s64[(size_t(h) * 128u + r) * 64u + c];
                    const double vv = double(in.V[((size_t(t) * kHeads + h) * 3u + j) * 64u + c]);
                    const double e = beta * (vv - p);
                    for (int r = 0; r < 128; ++r)
                        s64[(size_t(h) * 128u + r) * 64u + c] += k64[r] * e;
                }
            }
        }
        // output projection + compare
        for (int h = 0; h < kHeads; ++h) {
            double sq = 0.0, sqo = 0.0, maxd = 0.0;
            for (int c = 0; c < 64; ++c) {
                double o = 0.0;
                for (int r = 0; r < 128; ++r)
                    o += double(in.Q[(size_t(t) * kHeads + h) * 128u + r]) *
                         s64[(size_t(h) * 128u + r) * 64u + c];
                const double of = double(on[t][size_t(h) * 64u + c]);
                const double d = std::fabs(o - of);
                if (d > maxd) maxd = d;
                sq += o * o;
                sqo += of * of;
            }
            const double rel = maxd / std::sqrt(sq / 64.0 + 1e-30);
            if (rel > max_rel) max_rel = rel;
            (void)sqo;
        }
    }
    std::printf("[fp64-oracle] online FP32 vs FP64: max rel err = %.3e\n", max_rel);
    check_true(max_rel < 1e-4, "FP32 CPU ref must match FP64 oracle within FP32 rounding");
}

}  // namespace

int main() {
    test_toggle();
    test_bit_exact();
    test_fp64_oracle();

    std::printf("SUMMARY: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
