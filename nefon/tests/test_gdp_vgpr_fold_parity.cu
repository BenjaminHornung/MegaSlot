// ============================================================================
// W4D-2: K3 GDP-Left-Fold — GPU parity test (HIP/gfx1100, morning GPU gate)
// ============================================================================
// Audit #2 finding 1: AGENTS.md requires a GPU parity test per new kernel;
// the CPU suite (test_gdp_vgpr_fold_cpu.cpp) only self-compares. This test
// compares launch_gdp_vgpr_fold against BOTH references on GPU:
//
//   B) Bit-exact (0 deviating 32-bit words) vs the CPU reference
//      gdp_vgpr_fold_cpu_reference — this is the kernel's contract
//      (tests/test_gdp_vgpr_fold_cpu.cpp proves the same on CPU over
//      a = 0..32, 0 / 8,515,584 deviating words). Covered launches:
//        B1 speculative-only  (mc=0, m=8)          — outputs + untouched state
//        B2 commit-only       (mc=5, m=0, out=nullptr) — new null-out contract
//        B3 mixed             (mc=3, m=5)          — outputs + committed state
//        B4 two-launch carry-over (mc=8,m=0) then (mc=0,m=4) at token offset 8
//
//   C) Tolerance vs the existing H3 reference path launch_gdp_recurrence_h3
//      (nemochonk_kernels.cu, gdp_recurrence_h3_dk128_dv64_kernel for M<32).
//      NOT bit-exact by construction: the H3 kernel L2-normalizes q/k inside
//      the kernel (rsqrtf + warp reductions) and applies __expf(g_log), while
//      the fold path consumes host-normalized k/q and a host-computed linear
//      g = expf(g_log); the FP accumulation order also differs. Mathematically
//      equivalent Householder recurrence => dual tolerance (Audit2b re-audit
//      P2: an elementwise RELATIVE bound is meaningless for near-zero state
//      values — the Opus FP32 model measured C2 1.8e-2 / C3 state 8.7e-3
//      elementwise while the L2 norm error is ~1e-7). Section C requires
//      BOTH criteria:
//        1. norm-based:  ||a-b||_2 / max(||b||_2, 1e-6) < 1e-5
//        2. absolute:    max_i |a_i - b_i| <= 1e-5 (per-element)
//        C1 outputs       fold(mc=0,m=8) vs H3(M=8) from the same S0
//        C2 commit state  fold(mc=5,m=0) vs H3(M=5) from the same S0
//        C3 mixed         fold(mc=3,m=5) vs H3(M=3) then H3(M=5) carry-over
//
//      State layout note: fold state [24][4][16][128] (h,cg,col,row) and H3
//      state [H_V][DV][DK] (h,dv,dk) are the SAME linear buffer
//      (dv = cg*16+col, dk = row), so one state buffer serves both paths.
//      Output layouts also coincide ([t][h][dv]).
//
//   Toggle on/off: with NEFON_GDP_VGPR_FOLD unset the launcher must return
//   false (checked first and last); the toggle is resolved once per process
//   (Audit #2 finding 5), so this test uses the test-only reset hook
//   gdp_vgpr_fold_reset_toggle_for_testing() between phases.
//
// HIP-only: on non-HIP builds main() prints a skip notice and exits 0 (the
// CMake snippet registers this target only when NEFON_USE_HIP=ON).
//
// DO NOT RUN in offline/CPU-only windows — this test executes GPU kernels.
// Build (CMake snippet in the Audit #2 report):
//   add_executable(test_gdp_vgpr_fold_parity tests/test_gdp_vgpr_fold_parity.cu)
//   target_link_libraries(test_gdp_vgpr_fold_parity PRIVATE nefon_core)
//   add_test(NAME gdp_vgpr_fold_parity COMMAND test_gdp_vgpr_fold_parity)
//   set_tests_properties(gdp_vgpr_fold_parity PROPERTIES LABELS "gpu")
//
// Offline compile-check only (no run), from the repo root in WSL:
//   CLANG=/home/hornung/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3/lib/llvm/bin/clang
//   $CLANG -x hip --offload-arch=gfx1100 -O3 --cuda-device-only \
//     -mllvm -amdgpu-enable-vopd=0 -ffp-contract=off \
//     -DNEFON_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1 \
//     -I nefon/include/hip_compat -I nefon/include \
//     -include nefon/include/hip_compat/cuda_runtime.h \
//     -c nefon/tests/test_gdp_vgpr_fold_parity.cu -o /tmp/gdp_parity.o
// ============================================================================

#include "env_compat.hpp"
#include "nemochonk_gdp_vgpr_fold.cuh"
#include "nemochonk_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if !defined(__HIP_PLATFORM_AMD__)

int main() {
    std::printf("gdp_vgpr_fold_parity: SKIP (HIP-only test; built without __HIP_PLATFORM_AMD__)\n");
    return 0;
}

#else

using namespace hf::nemochonk;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", msg);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

void chk(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA/HIP ERR] %s: %d (%s)\n",
                     what, static_cast<int>(err), cudaGetErrorString(err));
        ++g_fail;
    }
}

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
void unset_both_spellings() {
    unset_env_direct("MEGASLOT_GDP_VGPR_FOLD");
    unset_env_direct("NEFON_GDP_VGPR_FOLD");
}

// Counts 32-bit words that differ between two float buffers (bit-exact check).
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

// Section C cross-path tolerance (Audit2b re-audit P2): an elementwise
// RELATIVE bound is meaningless for near-zero state values (Opus FP32 model:
// C2 1.8e-2, C3 state 8.7e-3 elementwise, while the L2 norm error is ~1e-7),
// so section C requires BOTH criteria:
//   1. norm-based relative: ||a-b||_2 / max(||b||_2, kH3NormEps) < kH3TolNormRel
//   2. per-element absolute: max_i |a_i - b_i| <= kH3TolAbs
constexpr float kH3TolNormRel = 1e-5f;  // norm-based relative bound
constexpr float kH3TolAbs = 1e-5f;      // per-element absolute bound
constexpr float kH3NormEps = 1e-6f;     // floor for ||b||_2 in the denominator

// Both section C tolerance metrics for one tensor pair. Norms accumulate in
// double so the 196608-element state cannot overflow/underflow FP32.
struct H3TolMetrics {
    float rel_l2 = 0.0f;   // ||a-b||_2 / max(||b||_2, kH3NormEps)
    float max_abs = 0.0f;  // max_i |a_i - b_i|
};

H3TolMetrics h3_tol_metrics(const std::vector<float>& a,
                            const std::vector<float>& b) {
    H3TolMetrics m;
    const size_t n = std::min(a.size(), b.size());
    double diff_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) -
                                   static_cast<double>(b[i]));
        if (d > static_cast<double>(m.max_abs)) {
            m.max_abs = static_cast<float>(d);
        }
        diff_sq += d * d;
        const double bb = static_cast<double>(b[i]);
        ref_sq += bb * bb;
    }
    const double denom =
        std::max(std::sqrt(ref_sq), static_cast<double>(kH3NormEps));
    m.rel_l2 = static_cast<float>(std::sqrt(diff_sq) / denom);
    return m;
}

// ---- shape constants (Core v6 GDP-H3: H_QK == H_V == 24, DK=128, DV=64, R=3) ----
constexpr int kHeads = 24;   // H_QK == H_V
constexpr int kDK = 128;
constexpr int kDV = 64;
constexpr int kR = 3;
constexpr int kT = 16;       // tokens generated

// H3 qkv_convolved per-token stride: q[H_QK*DK] | k[H_QK*R*DK] | v[H_V*R*DV].
constexpr size_t kQDim = size_t(kHeads) * kDK;             // 3072
constexpr size_t kKDim = size_t(kHeads) * kR * kDK;        // 9216
constexpr size_t kVDim = size_t(kHeads) * kR * kDV;        // 4608
constexpr size_t kQkvDim = kQDim + kKDim + kVDim;          // 16896

// Fold input strides per token.
constexpr size_t kFoldKStride  = size_t(kHeads) * kR * kDK;  // 9216
constexpr size_t kFoldVStride  = size_t(kHeads) * kR * kDV;  // 4608
constexpr size_t kFoldQStride  = size_t(kHeads) * kDK;       // 3072
constexpr size_t kFoldBGStride = size_t(kHeads) * 4;         // 96

struct Inputs {
    // H3 path inputs.
    std::vector<float> qkv;    // [kT][kQkvDim]
    std::vector<float> g_log;  // [kT][kHeads]  log-decay (negative)
    std::vector<float> beta;   // [kT][kHeads][kR]
    // Fold path inputs (host-prepared from the same raw draws).
    std::vector<float> k_fold;   // [kT][24][3][128] unit L2
    std::vector<float> v_fold;   // [kT][24][3][64]
    std::vector<float> q_fold;   // [kT][24][128] L2-normalized x 1/sqrt(128)
    std::vector<float> bg_fold;  // [kT][24][4] {beta0..2, g_linear}
    std::vector<float> S0;       // [24*64*128] initial state (shared layout)
};

Inputs make_inputs() {
    std::mt19937 rng(3);  // same seed as the CPU suite / Paket #3
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni01(0.0f, 1.0f);
    std::normal_distribution<float> decay_norm(-6.0f, 2.0f);

    Inputs in;
    in.qkv.resize(size_t(kT) * kQkvDim);
    in.g_log.resize(size_t(kT) * kHeads);
    in.beta.resize(size_t(kT) * kHeads * kR);
    in.k_fold.resize(size_t(kT) * kFoldKStride);
    in.v_fold.resize(size_t(kT) * kFoldVStride);
    in.q_fold.resize(size_t(kT) * kFoldQStride);
    in.bg_fold.resize(size_t(kT) * kFoldBGStride);
    in.S0.resize(kGdpVgprFoldStateElems);

    for (int t = 0; t < kT; ++t) {
        float* row = in.qkv.data() + size_t(t) * kQkvDim;
        for (int h = 0; h < kHeads; ++h) {
            // q raw -> H3 slot; host-normalized (x 1/sqrt(DK)) -> fold slot.
            float q_raw[kDK];
            float q_sq = 0.0f;
            for (int r = 0; r < kDK; ++r) {
                q_raw[r] = norm(rng);
                q_sq += q_raw[r] * q_raw[r];
            }
            const float q_inv = (1.0f / std::sqrt(q_sq + 1e-6f)) * (1.0f / std::sqrt(float(kDK)));
            for (int r = 0; r < kDK; ++r) {
                row[size_t(h) * kDK + r] = q_raw[r];
                in.q_fold[(size_t(t) * kHeads + h) * kDK + r] = q_raw[r] * q_inv;
            }
            // k raw per householder -> H3 slot; host unit-normalized -> fold.
            for (int u = 0; u < kR; ++u) {
                float k_raw[kDK];
                float k_sq = 0.0f;
                for (int r = 0; r < kDK; ++r) {
                    k_raw[r] = norm(rng);
                    k_sq += k_raw[r] * k_raw[r];
                }
                const float k_inv = 1.0f / std::sqrt(k_sq + 1e-6f);
                for (int r = 0; r < kDK; ++r) {
                    row[kQDim + (size_t(h) * kR + u) * kDK + r] = k_raw[r];
                    in.k_fold[((size_t(t) * kHeads + h) * kR + u) * kDK + r] = k_raw[r] * k_inv;
                }
                for (int i = 0; i < kDV; ++i) {
                    const float vv = norm(rng);
                    row[kQDim + kKDim + (size_t(h) * kR + u) * kDV + i] = vv;
                    in.v_fold[((size_t(t) * kHeads + h) * kR + u) * kDV + i] = vv;
                }
                const float b = 2.0f * uni01(rng);
                in.beta[(size_t(t) * kHeads + h) * kR + u] = b;
                in.bg_fold[(size_t(t) * kHeads + h) * 4 + u] = b;
            }
            // decay: g_log ~ -softplus(N(-6,2)); fold gets g_linear = expf(g_log).
            const float x = decay_norm(rng);
            const float g_log = -std::log1p(std::exp(x));
            in.g_log[size_t(t) * kHeads + h] = g_log;
            in.bg_fold[(size_t(t) * kHeads + h) * 4 + 3] = std::exp(g_log);
        }
    }
    for (size_t i = 0; i < in.S0.size(); ++i) in.S0[i] = norm(rng);
    return in;
}

// ---- device buffers ----
struct Dev {
    float* qkv = nullptr;
    float* g_log = nullptr;
    float* beta = nullptr;
    float* k_fold = nullptr;
    float* v_fold = nullptr;
    float* q_fold = nullptr;
    float* bg_fold = nullptr;
    float* state = nullptr;
    float* out_h3 = nullptr;
    float* out_fold = nullptr;

    void alloc(const Inputs& in, int max_m) {
        chk(cudaMalloc(&qkv, in.qkv.size() * sizeof(float)), "malloc qkv");
        chk(cudaMalloc(&g_log, in.g_log.size() * sizeof(float)), "malloc g_log");
        chk(cudaMalloc(&beta, in.beta.size() * sizeof(float)), "malloc beta");
        chk(cudaMalloc(&k_fold, in.k_fold.size() * sizeof(float)), "malloc k_fold");
        chk(cudaMalloc(&v_fold, in.v_fold.size() * sizeof(float)), "malloc v_fold");
        chk(cudaMalloc(&q_fold, in.q_fold.size() * sizeof(float)), "malloc q_fold");
        chk(cudaMalloc(&bg_fold, in.bg_fold.size() * sizeof(float)), "malloc bg_fold");
        chk(cudaMalloc(&state, in.S0.size() * sizeof(float)), "malloc state");
        chk(cudaMalloc(&out_h3, size_t(max_m) * kHeads * kDV * sizeof(float)), "malloc out_h3");
        chk(cudaMalloc(&out_fold, size_t(max_m) * kHeads * kDV * sizeof(float)), "malloc out_fold");
        chk(cudaMemcpy(qkv, in.qkv.data(), in.qkv.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d qkv");
        chk(cudaMemcpy(g_log, in.g_log.data(), in.g_log.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d g_log");
        chk(cudaMemcpy(beta, in.beta.data(), in.beta.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d beta");
        chk(cudaMemcpy(k_fold, in.k_fold.data(), in.k_fold.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d k_fold");
        chk(cudaMemcpy(v_fold, in.v_fold.data(), in.v_fold.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d v_fold");
        chk(cudaMemcpy(q_fold, in.q_fold.data(), in.q_fold.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q_fold");
        chk(cudaMemcpy(bg_fold, in.bg_fold.data(), in.bg_fold.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d bg_fold");
    }
    void free_all() {
        (void)cudaFree(qkv); (void)cudaFree(g_log); (void)cudaFree(beta);
        (void)cudaFree(k_fold); (void)cudaFree(v_fold); (void)cudaFree(q_fold);
        (void)cudaFree(bg_fold);
        (void)cudaFree(state); (void)cudaFree(out_h3); (void)cudaFree(out_fold);
    }
    void set_state(const std::vector<float>& s) {
        chk(cudaMemcpy(state, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d state");
    }
    std::vector<float> get_state(size_t n) {
        std::vector<float> s(n);
        chk(cudaMemcpy(s.data(), state, n * sizeof(float), cudaMemcpyDeviceToHost), "d2h state");
        return s;
    }
    std::vector<float> get_out(float* buf, size_t n) {
        std::vector<float> o(n);
        chk(cudaMemcpy(o.data(), buf, n * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");
        return o;
    }
};

// Runs the fold CPU reference on the first mc+m tokens (or from a token
// offset) exactly like the GPU launcher would.
void cpu_ref_fold(const Inputs& in, std::vector<float>& state,
                  int token_offset, int mc, int m, std::vector<float>& out) {
    out.assign(size_t(m > 0 ? m : 1) * kHeads * kDV, 0.0f);
    gdp_vgpr_fold_cpu_reference(
        state.data(),
        in.k_fold.data() + size_t(token_offset) * kFoldKStride,
        in.v_fold.data() + size_t(token_offset) * kFoldVStride,
        in.q_fold.data() + size_t(token_offset) * kFoldQStride,
        in.bg_fold.data() + size_t(token_offset) * kFoldBGStride,
        out.data(),
        uint32_t(mc), uint32_t(m));
}

// GPU fold launch helper: resets state, launches, syncs, returns launch ok.
bool gpu_fold(Dev& d, const std::vector<float>& s0,
              int token_offset, int mc, int m, float* out_buf) {
    d.set_state(s0);
    const bool ok = launch_gdp_vgpr_fold(
        d.state,
        d.k_fold + size_t(token_offset) * kFoldKStride,
        d.v_fold + size_t(token_offset) * kFoldVStride,
        d.q_fold + size_t(token_offset) * kFoldQStride,
        d.bg_fold + size_t(token_offset) * kFoldBGStride,
        out_buf, mc, m, nullptr);
    chk(cudaGetLastError(), "fold launch");
    chk(cudaDeviceSynchronize(), "fold sync");
    return ok;
}

// GPU H3 launch helper over M tokens starting at token_offset.
void gpu_h3(Dev& d, const std::vector<float>& s0, int token_offset, int M) {
    d.set_state(s0);
    launch_gdp_recurrence_h3(
        d.qkv + size_t(token_offset) * kQkvDim,
        d.g_log + size_t(token_offset) * kHeads,
        d.beta + size_t(token_offset) * kHeads * kR,
        d.state, d.out_h3,
        M, kHeads, kHeads, kDK, kDV, kR, nullptr);
    chk(cudaGetLastError(), "h3 launch");
    chk(cudaDeviceSynchronize(), "h3 sync");
}

// ============================================================================
// B) bit-exact vs CPU reference
// ============================================================================
void test_bit_exact_vs_cpu_ref(const Inputs& in, Dev& d) {
    const size_t n_state = in.S0.size();

    // B1: speculative-only (mc=0, m=8): outputs bit-exact; state untouched.
    {
        std::vector<float> ref_state = in.S0, ref_out;
        cpu_ref_fold(in, ref_state, 0, 0, 8, ref_out);
        check(gpu_fold(d, in.S0, 0, 0, 8, d.out_fold), "B1: fold launch (mc=0,m=8) returns true");
        const std::vector<float> got_out = d.get_out(d.out_fold, size_t(8) * kHeads * kDV);
        const std::vector<float> got_state = d.get_state(n_state);
        const size_t bad_out = count_deviating_words(got_out, ref_out);
        const size_t bad_state = count_deviating_words(got_state, in.S0);
        std::printf("[B1] speculative-only: out deviating=%zu state deviating=%zu (want 0/0)\n",
                    bad_out, bad_state);
        check(bad_out == 0, "B1: outputs bit-exact vs CPU reference");
        check(bad_state == 0, "B1: speculative launch leaves committed state untouched");
    }

    // B2: commit-only (mc=5, m=0, out=nullptr) — the Audit #2 finding-4 contract.
    {
        std::vector<float> ref_state = in.S0, ref_out;
        cpu_ref_fold(in, ref_state, 0, 5, 0, ref_out);
        check(gpu_fold(d, in.S0, 0, 5, 0, nullptr), "B2: commit-only launch (mc=5,m=0,out=null) returns true");
        const std::vector<float> got_state = d.get_state(n_state);
        const size_t bad_state = count_deviating_words(got_state, ref_state);
        std::printf("[B2] commit-only: state deviating=%zu (want 0)\n", bad_state);
        check(bad_state == 0, "B2: committed state bit-exact vs CPU reference");
    }

    // B3: mixed (mc=3, m=5): outputs + committed state bit-exact.
    {
        std::vector<float> ref_state = in.S0, ref_out;
        cpu_ref_fold(in, ref_state, 0, 3, 5, ref_out);
        check(gpu_fold(d, in.S0, 0, 3, 5, d.out_fold), "B3: mixed launch (mc=3,m=5) returns true");
        const std::vector<float> got_out = d.get_out(d.out_fold, size_t(5) * kHeads * kDV);
        const std::vector<float> got_state = d.get_state(n_state);
        const size_t bad_out = count_deviating_words(got_out, ref_out);
        const size_t bad_state = count_deviating_words(got_state, ref_state);
        std::printf("[B3] mixed: out deviating=%zu state deviating=%zu (want 0/0)\n",
                    bad_out, bad_state);
        check(bad_out == 0, "B3: outputs bit-exact vs CPU reference");
        check(bad_state == 0, "B3: committed state bit-exact vs CPU reference");
    }

    // B4: two-launch carry-over: (mc=8,m=0) commit, then (mc=0,m=4) at offset 8.
    {
        std::vector<float> ref_state = in.S0, ref_out1, ref_out2;
        cpu_ref_fold(in, ref_state, 0, 8, 0, ref_out1);
        cpu_ref_fold(in, ref_state, 8, 0, 4, ref_out2);
        check(gpu_fold(d, in.S0, 0, 8, 0, nullptr), "B4: first launch (mc=8,m=0) returns true");
        // Second launch continues from the device state left by the first.
        const bool ok2 = launch_gdp_vgpr_fold(
            d.state,
            d.k_fold + size_t(8) * kFoldKStride,
            d.v_fold + size_t(8) * kFoldVStride,
            d.q_fold + size_t(8) * kFoldQStride,
            d.bg_fold + size_t(8) * kFoldBGStride,
            d.out_fold, 0, 4, nullptr);
        chk(cudaGetLastError(), "B4 second launch");
        chk(cudaDeviceSynchronize(), "B4 sync");
        check(ok2, "B4: second launch (mc=0,m=4 @offset 8) returns true");
        const std::vector<float> got_out = d.get_out(d.out_fold, size_t(4) * kHeads * kDV);
        const std::vector<float> got_state = d.get_state(n_state);
        const size_t bad_out = count_deviating_words(got_out, ref_out2);
        const size_t bad_state = count_deviating_words(got_state, ref_state);
        std::printf("[B4] carry-over: out deviating=%zu state deviating=%zu (want 0/0)\n",
                    bad_out, bad_state);
        check(bad_out == 0, "B4: second-launch outputs bit-exact vs CPU reference");
        check(bad_state == 0, "B4: carried state bit-exact vs CPU reference");
    }
}

// ============================================================================
// C) tolerance vs the existing H3 reference path
// ============================================================================
void test_vs_h3_reference(const Inputs& in, Dev& d) {
    const size_t n_state = in.S0.size();

    // C1: outputs — fold(mc=0,m=8) vs H3(M=8), both from S0.
    {
        gpu_h3(d, in.S0, 0, 8);
        const std::vector<float> h3_out = d.get_out(d.out_h3, size_t(8) * kHeads * kDV);
        check(gpu_fold(d, in.S0, 0, 0, 8, d.out_fold), "C1: fold launch returns true");
        const std::vector<float> fold_out = d.get_out(d.out_fold, size_t(8) * kHeads * kDV);
        const H3TolMetrics m = h3_tol_metrics(fold_out, h3_out);
        std::printf("[C1] outputs vs H3: rel_l2=%.3e max_abs=%.3e (tol rel_l2<%.0e, max_abs<=%.0e)\n",
                    m.rel_l2, m.max_abs, kH3TolNormRel, kH3TolAbs);
        check(m.rel_l2 < kH3TolNormRel && m.max_abs <= kH3TolAbs,
              "C1: fold outputs match H3 (norm-rel < 1e-5 AND max-abs <= 1e-5)");
    }

    // C2: committed state — fold(mc=5,m=0,out=null) vs H3(M=5), both from S0.
    {
        gpu_h3(d, in.S0, 0, 5);
        const std::vector<float> h3_state = d.get_state(n_state);
        check(gpu_fold(d, in.S0, 0, 5, 0, nullptr), "C2: fold commit-only launch returns true");
        const std::vector<float> fold_state = d.get_state(n_state);
        const H3TolMetrics m = h3_tol_metrics(fold_state, h3_state);
        std::printf("[C2] committed state vs H3: rel_l2=%.3e max_abs=%.3e (tol rel_l2<%.0e, max_abs<=%.0e)\n",
                    m.rel_l2, m.max_abs, kH3TolNormRel, kH3TolAbs);
        check(m.rel_l2 < kH3TolNormRel && m.max_abs <= kH3TolAbs,
              "C2: fold committed state matches H3 (norm-rel < 1e-5 AND max-abs <= 1e-5)");
    }

    // C3: mixed — fold(mc=3,m=5) vs H3(M=3) then H3(M=5) carry-over from token 3.
    {
        // H3 two-phase reference.
        gpu_h3(d, in.S0, 0, 3);
        const std::vector<float> h3_state3 = d.get_state(n_state);
        // Continue H3 from its own committed state, tokens 3..7.
        launch_gdp_recurrence_h3(
            d.qkv + size_t(3) * kQkvDim,
            d.g_log + size_t(3) * kHeads,
            d.beta + size_t(3) * kHeads * kR,
            d.state, d.out_h3,
            5, kHeads, kHeads, kDK, kDV, kR, nullptr);
        chk(cudaGetLastError(), "C3 h3 second launch");
        chk(cudaDeviceSynchronize(), "C3 h3 sync");
        const std::vector<float> h3_out = d.get_out(d.out_h3, size_t(5) * kHeads * kDV);

        // Fold one-shot mixed launch from S0.
        check(gpu_fold(d, in.S0, 0, 3, 5, d.out_fold), "C3: fold mixed launch returns true");
        const std::vector<float> fold_out = d.get_out(d.out_fold, size_t(5) * kHeads * kDV);
        const std::vector<float> fold_state = d.get_state(n_state);

        const H3TolMetrics m_o = h3_tol_metrics(fold_out, h3_out);
        const H3TolMetrics m_s = h3_tol_metrics(fold_state, h3_state3);
        std::printf("[C3] mixed vs H3: out rel_l2=%.3e max_abs=%.3e, state rel_l2=%.3e max_abs=%.3e (tol rel_l2<%.0e, max_abs<=%.0e)\n",
                    m_o.rel_l2, m_o.max_abs, m_s.rel_l2, m_s.max_abs,
                    kH3TolNormRel, kH3TolAbs);
        check(m_o.rel_l2 < kH3TolNormRel && m_o.max_abs <= kH3TolAbs,
              "C3: fold mixed outputs match H3 (norm-rel < 1e-5 AND max-abs <= 1e-5)");
        check(m_s.rel_l2 < kH3TolNormRel && m_s.max_abs <= kH3TolAbs,
              "C3: fold committed state matches H3 (norm-rel < 1e-5 AND max-abs <= 1e-5)");
    }
}

}  // namespace

int main() {
    std::printf("gdp_vgpr_fold_parity: HIP GPU parity gate (fold vs CPU ref bit-exact, vs H3 tolerance)\n");

    Inputs in = make_inputs();
    Dev d;
    d.alloc(in, 8);

    // --- toggle OFF (default): launcher must refuse ---
    unset_both_spellings();
    gdp_vgpr_fold_reset_toggle_for_testing();
    check(!gdp_vgpr_fold_enabled(), "toggle: default (unset) resolves OFF");
    d.set_state(in.S0);
    check(!launch_gdp_vgpr_fold(d.state, d.k_fold, d.v_fold, d.q_fold, d.bg_fold,
                                d.out_fold, 0, 1, nullptr),
          "toggle off: launcher returns false");
    chk(cudaGetLastError(), "toggle-off launch (no kernel expected)");

    // --- toggle ON ---
    set_env_direct("NEFON_GDP_VGPR_FOLD", "1");
    gdp_vgpr_fold_reset_toggle_for_testing();
    check(gdp_vgpr_fold_enabled(), "toggle: NEFON_GDP_VGPR_FOLD=1 resolves ON after reset");

    test_bit_exact_vs_cpu_ref(in, d);
    test_vs_h3_reference(in, d);

    // --- toggle OFF again at the end ---
    unset_both_spellings();
    gdp_vgpr_fold_reset_toggle_for_testing();
    check(!gdp_vgpr_fold_enabled(), "toggle: re-resolves OFF after unset+reset");
    d.set_state(in.S0);
    check(!launch_gdp_vgpr_fold(d.state, d.k_fold, d.v_fold, d.q_fold, d.bg_fold,
                                d.out_fold, 0, 1, nullptr),
          "toggle off (final): launcher returns false");

    d.free_all();
    std::printf("SUMMARY: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

#endif  // defined(__HIP_PLATFORM_AMD__)
