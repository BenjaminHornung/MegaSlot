// Wave-136-C: B=4 GDP-32L Launch Collapse (NEFON_B4_GDP_LAUNCH_COLLAPSE, default OFF) CPU tests.
// 0% GPU. Exercises the ONE shared implementation (nemochonk_w136_c_gdp_launch_collapse.hpp) that the
// HIP kernel (w136c_bf16_pair_fullocc_kernel in nemochonk_quant.cu), the engine host dispatch
// (run_mixer decay/beta branch) and the /api/stats telemetry all use.
//
//   [T1] settings_registry: unique names, the W136-C flag is Bool + default "0" + not reserved + doc.
//   [T2] eligibility matrix: every FulloccIneligible reason, the live B=4 M in {4,8,12} grid, the full
//        9..16 window, and the exact CTA counts (legacy ceil(M/4) vs dim3(ceil(N_tot/8), M)).
//   [T3] 64-seed BIT-EXACT parity: the legacy bf16_linear_direct_small_n_pair_kernel<NT,4,NTILE>
//        CTA/thread mapping (cta = m0/4, row_loc = tid>>3, k_lane = tid&7, g_row = ni*32+row_loc, smem
//        x staging) and the fullocc mapping (m = blockIdx.y, g_row = blockIdx.x*8 + row_loc, direct x
//        loads) are both driven through ref_lane_dot + ref_lane_butterfly; every (m, g_row) must be
//        written exactly once by each, with identical FP32 bits. A naive FP64->FP32 dot is reported as a
//        teeth check (it must differ from the lane-ordered result on most seeds, proving the oracle is
//        sensitive to reduction order).
//   [T4] launch accounting: launches_saved is TRUTHFULLY 0 for every decision (audit [C]); fullocc
//        dispatch / CTA before/after counters; flag ON + ineligible -> fallback, flag OFF -> no count.
//   [T5] telemetry record_dispatch accumulation + reset; /api/stats snapshot semantics.
//   [T6] flag parser (resolve_bool_env semantics) over the full truth table incl. null/empty/atoi.
#include "nemochonk_w136_c_gdp_launch_collapse.hpp"
#include "settings_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace w136c = hf::nemochonk::w136c;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        std::fflush(stdout);
        ++g_fails;
    }
}

// Deterministic PRNG (reproducible across libstdc++ versions).
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(s >> 33);
    }
    int below(int n) { return static_cast<int>(next() % static_cast<uint32_t>(n)); }
    float uniform(float lo, float hi) { return lo + (hi - lo) * (static_cast<float>(next() >> 8) / 16777216.0f); }
};

uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Random BF16 with a mix of magnitudes (incl. subnormals and large exponents) to stress FMA rounding.
uint16_t rand_bf16(Lcg& r, int magnitude_bucket) {
    float f;
    switch (magnitude_bucket) {
        case 0: f = r.uniform(-1.0f, 1.0f); break;
        case 1: f = r.uniform(-1e-3f, 1e-3f); break;
        case 2: f = r.uniform(-64.0f, 64.0f); break;
        case 3: f = (r.below(2) ? 1e-30f : -1e-30f) * r.uniform(0.5f, 1.5f); break;  // BF16-subnormal-ish
        default: f = r.uniform(-1e4f, 1e4f); break;
    }
    // round-to-nearest-even BF16 (the model weights are BF16; emulate the FP32->BF16 truncation+RN)
    uint32_t u = f32_bits(f);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    // Clear NaN/Inf produced by overflow to keep the oracle finite
    if (((u >> 23) & 0xFFu) == 0xFFu) u = (u & 0xFF800000u) | 0x7F000000u;
    return static_cast<uint16_t>(u >> 16);
}

// ---- Legacy kernel model: bf16_linear_direct_small_n_pair_kernel<NT, BM=4, NTILE> --------------------
// Faithful host emulation of the legacy M>8 small-N path (K % 64 == 0 => every tile is full, so the
// k_rem tail branch is never taken; it is kept for fidelity). Writes y0[M][N0] and y1[M][N1].
void legacy_kernel_model(const std::vector<uint16_t>& W0, int N0, std::vector<float>& y0,
                         const std::vector<uint16_t>& W1, int N1, std::vector<float>& y1,
                         const std::vector<float>& x, int M, int K, std::vector<int>& write_count) {
    constexpr int BM = 4;
    constexpr int BK = 64;
    const int N_tot = N0 + N1;
    const int ntile = (N_tot + 31) / 32;  // MAX_NIT picked as N_tot <= 32/64/96/128 -> 1/2/3/4
    const int ctas = (M + BM - 1) / BM;
    const int k_tiles = (K + BK - 1) / BK;
    std::fill(y0.begin(), y0.end(), std::nanf(""));
    std::fill(y1.begin(), y1.end(), std::nanf(""));
    write_count.assign(static_cast<size_t>(M) * N_tot, 0);
    for (int cta = 0; cta < ctas; ++cta) {
        const int m0 = cta * BM;
        const int m_cnt = (BM < M - m0) ? BM : (M - m0);
        if (m_cnt <= 0) continue;
        // per-thread accumulators acc[ni][mb]
        std::vector<float> acc(static_cast<size_t>(256) * ntile * BM, 0.0f);
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int k0 = kt * BK;
            const int k_rem = (BK < K - k0) ? BK : (K - k0);
            // cooperative s_x[m_cnt][BK] load (float4); values identical to x[m0+mb][k0+col]
            std::vector<float> s_x(static_cast<size_t>(m_cnt) * BK, 0.0f);
            for (int mb = 0; mb < m_cnt; ++mb) {
                for (int col = 0; col < k_rem; ++col) {
                    s_x[static_cast<size_t>(mb) * BK + col] = x[static_cast<size_t>(m0 + mb) * K + k0 + col];
                }
            }
            for (int tid = 0; tid < 256; ++tid) {
                const int row_loc = tid >> 3;
                const int k_lane = tid & 7;
                const int k_off = k_lane << 3;
                if (k_off < k_rem) {
                    for (int ni = 0; ni < ntile; ++ni) {
                        const int g_row = ni * 32 + row_loc;
                        if (g_row >= N_tot) continue;
                        const bool is_w1 = (g_row >= N0);
                        const int row = is_w1 ? (g_row - N0) : g_row;
                        const std::vector<uint16_t>& W = is_w1 ? W1 : W0;
                        const uint16_t* w_row = W.data() + static_cast<size_t>(row) * K + k0 + k_off;
                        float w[8];
                        for (int t = 0; t < 8; ++t) w[t] = w136c::bf16_bits_to_f32((k_off + 7 < k_rem) ? w_row[t] : (t < k_rem - k_off ? w_row[t] : uint16_t(0)));
                        for (int mb = 0; mb < BM; ++mb) {
                            if (mb < m_cnt) {
                                const float* sx = &s_x[static_cast<size_t>(mb) * BK + k_off];
                                float s = fmaf(w[0], sx[0], w[1] * sx[1]);
                                s = fmaf(w[2], sx[2], s);
                                s = fmaf(w[3], sx[3], s);
                                s = fmaf(w[4], sx[4], s);
                                s = fmaf(w[5], sx[5], s);
                                s = fmaf(w[6], sx[6], s);
                                s = fmaf(w[7], sx[7], s);
                                acc[(static_cast<size_t>(tid) * ntile + ni) * BM + mb] += s;
                            }
                        }
                    }
                }
            }
        }
        // epilogue: 8-lane __shfl_down_sync butterfly inside each 8-lane row group, k_lane 0 writes
        for (int ni = 0; ni < ntile; ++ni) {
            for (int row_loc = 0; row_loc < 32; ++row_loc) {
                const int g_row = ni * 32 + row_loc;
                const bool is_w1 = (g_row >= N0);
                const int row = is_w1 ? (g_row - N0) : g_row;
                const int N_cur = is_w1 ? N1 : N0;
                std::vector<float>& y = is_w1 ? y1 : y0;
                for (int mb = 0; mb < BM; ++mb) {
                    float a[8];
                    for (int l = 0; l < 8; ++l) {
                        const int tid = (row_loc << 3) | l;
                        a[l] = acc[(static_cast<size_t>(tid) * ntile + ni) * BM + mb];
                    }
                    // exact __shfl_down_sync(0xFFFFFFFF, v, off) for off = 4,2,1 within a 32-lane warp:
                    // simulate all 32 lanes of the warp so cross-group reads (lanes 8+ / beyond 31) match HW.
                    float v[32];
                    const int warp_base = (row_loc >> 2) << 2;  // row groups 0..3 -> warp 0, 4..7 -> warp 1, ...
                    for (int lane = 0; lane < 32; ++lane) {
                        const int rl = warp_base + (lane >> 3);
                        const int l = lane & 7;
                        const bool valid = (rl < 32);
                        v[lane] = valid ? acc[(static_cast<size_t>((rl << 3) | l) * ntile + ni) * BM + mb] : 0.0f;
                    }
                    (void)warp_base;
                    for (int off = 4; off > 0; off >>= 1) {
                        float nv[32];
                        for (int lane = 0; lane < 32; ++lane) {
                            nv[lane] = v[lane] + ((lane + off < 32) ? v[lane + off] : v[lane]);
                        }
                        std::memcpy(v, nv, sizeof(v));
                    }
                    const int lane0 = (row_loc & 3) << 3;  // lane of (row_loc, k_lane 0) inside its warp
                    const float out = v[lane0];
                    const auto widx = w136c::legacy_index(cta, (row_loc << 3) | 0, ni, mb, M, N_tot);
                    if (widx.writes) {
                        y[static_cast<size_t>(widx.m) * N_cur + row] = out;
                        write_count[static_cast<size_t>(widx.m) * N_tot + g_row] += 1;
                    }
                    // Cross-check: lane-0 result must equal the closed-form butterfly on its own group.
                    if (out != w136c::ref_lane_butterfly(a) && widx.writes) {
                        check(false, "legacy: warp-simulated butterfly != ref_lane_butterfly");
                    }
                }
            }
        }
    }
}

// ---- Fullocc kernel model: w136c_bf16_pair_fullocc_kernel<NT> (64 threads, dim3(ceil(N_tot/8), M)) -----
void fullocc_kernel_model(const std::vector<uint16_t>& W0, int N0, std::vector<float>& y0,
                          const std::vector<uint16_t>& W1, int N1, std::vector<float>& y1,
                          const std::vector<float>& x, int M, int K, std::vector<int>& write_count) {
    const int N_tot = N0 + N1;
    const int grid_x = w136c::cdiv_int(N_tot, w136c::kFulloccRowsPerCta);
    std::fill(y0.begin(), y0.end(), std::nanf(""));
    std::fill(y1.begin(), y1.end(), std::nanf(""));
    write_count.assign(static_cast<size_t>(M) * N_tot, 0);
    for (int by = 0; by < M; ++by) {
        for (int bx = 0; bx < grid_x; ++bx) {
            // per-thread acc over 8-lane groups
            float acc[64] = {};
            for (int tid = 0; tid < 64; ++tid) {
                const auto ix = w136c::fullocc_index(bx, by, tid, N_tot);
                if (ix.g_row >= N_tot) continue;  // early return in the kernel
                const bool is_w1 = (ix.g_row >= N0);
                const int row = is_w1 ? (ix.g_row - N0) : ix.g_row;
                const std::vector<uint16_t>& W = is_w1 ? W1 : W0;
                const uint16_t* w_row = W.data() + static_cast<size_t>(row) * K;
                const float* x_row = x.data() + static_cast<size_t>(by) * K;
                acc[tid] = w136c::ref_lane_dot(w_row, x_row, tid & 7, K);
            }
            for (int tid = 0; tid < 64; ++tid) {
                const auto ix = w136c::fullocc_index(bx, by, tid, N_tot);
                if (!ix.writes) continue;
                const bool is_w1 = (ix.g_row >= N0);
                const int row = is_w1 ? (ix.g_row - N0) : ix.g_row;
                const int N_cur = is_w1 ? N1 : N0;
                std::vector<float>& y = is_w1 ? y1 : y0;
                float a[8];
                for (int l = 0; l < 8; ++l) a[l] = acc[(tid & ~7) | l];
                const float out = w136c::ref_lane_butterfly(a);
                y[static_cast<size_t>(ix.m) * N_cur + row] = out;
                write_count[static_cast<size_t>(ix.m) * N_tot + ix.g_row] += 1;
            }
        }
    }
}

// ---- [T1] -----------------------------------------------------------------------------------------
void test_settings_registry() {
    std::set<std::string_view> names;
    const hf::settings::Spec* spec = nullptr;
    for (const auto& s : hf::settings::registry()) {
        const std::string_view nm(s.name);
        check(names.insert(nm).second, "settings_registry: duplicate setting name");
        if (nm == hf::nemochonk::w136c::kEnvName) spec = &s;
    }
    check(spec != nullptr, "NEFON_B4_GDP_LAUNCH_COLLAPSE must be registered");
    if (spec) {
        check(spec->type == hf::settings::Type::Bool, "W136-C flag must be Bool");
        check(std::string_view(spec->default_value) == "0", "W136-C flag MUST default to \"0\" (legacy bit-identical)");
        check(!spec->reserved, "W136-C flag must be wired (not reserved)");
        check(std::string_view(spec->doc).find("Wave-136-C") != std::string_view::npos, "W136-C doc string");
    }
    std::printf("[T1] settings_registry unique (%zu total), W136-C Bool + default \"0\" + wired\n",
                names.size());
}

// ---- [T2] -----------------------------------------------------------------------------------------
hf::nemochonk::w136c::FulloccEligibilityInput live_input(int M) {
    // Live GDP layer: w_decay [24,3072] BF16, w_beta [72,3072] BF16 (verified in core_v75s_final_exl3
    // safetensors: layers.N.attention.w_decay.weight BF16 [24,3072], w_beta.weight BF16 [72,3072]).
    hf::nemochonk::w136c::FulloccEligibilityInput in{};
    in.flag_on = 1;
    in.has_batch_pkt = 1;
    in.M = M;
    in.N0 = 24;
    in.N1 = 72;
    in.K = 3072;
    in.early_stop_nonnull = 0;
    in.w0 = 0x7f0000000000ULL;  // 16 B aligned
    in.w1 = 0x7f0000010000ULL;
    in.x = 0x7f0000020000ULL;
    in.add_to_y = 0;
    return in;
}

void test_eligibility_matrix() {
    namespace w = hf::nemochonk::w136c;
    using R = w::FulloccIneligible;
    // Live B=4 grid: M in {4,8,12}. Only the m=3 pass (M=12) is eligible (M<=8 already 96-CTA).
    {
        const auto d4 = w::evaluate_fullocc(live_input(4));
        check(!d4.eligible && d4.reason == R::MTooSmall, "M=4 -> MTooSmall (legacy bf16_gemv_pair_splitk 96 CTAs)");
        const auto d8 = w::evaluate_fullocc(live_input(8));
        check(!d8.eligible && d8.reason == R::MTooSmall, "M=8 -> MTooSmall");
        const auto d12 = w::evaluate_fullocc(live_input(12));
        check(d12.eligible && d12.reason == R::None, "M=12 live GDP shape -> eligible");
        check(d12.grid_x == 12 && d12.grid_y == 12 && d12.fullocc_ctas == 144, "M=12: dim3(12,12) = 144 CTAs");
        check(d12.legacy_bm == 4 && d12.legacy_ctas == 3, "M=12: legacy ceil(12/4) = 3 CTAs");
        check(d12.threads == w::kFulloccThreads && w::kFulloccThreads == 64, "64 threads");
        check(d12.launches_before == 1 && d12.launches_after == 1, "launches 1 -> 1 (occupancy collapse, not a launch collapse)");
    }
    // Full 9..16 window on the live shape.
    for (int M = 9; M <= 16; ++M) {
        const auto d = w::evaluate_fullocc(live_input(M));
        check(d.eligible, "9..16 window eligible on live shape");
        check(d.grid_y == M && d.fullocc_ctas == 12 * M, "fullocc CTAs = 12 * M");
        check(d.legacy_ctas == w::cdiv_int(M, 4), "legacy CTAs = ceil(M/4)");
    }
    // Every ineligible reason.
    {
        auto in = live_input(12);
        in.flag_on = 0;
        check(w::evaluate_fullocc(in).reason == R::FlagOff, "FlagOff");
        in = live_input(12); in.has_batch_pkt = 0;
        check(w::evaluate_fullocc(in).reason == R::NotBatchPath, "NotBatchPath (d_batch_pkt == nullptr)");
        in = live_input(12); in.M = 8;
        check(w::evaluate_fullocc(in).reason == R::MTooSmall, "MTooSmall at 8");
        in = live_input(12); in.M = 17;
        check(w::evaluate_fullocc(in).reason == R::MTooLarge, "MTooLarge at 17");
        in = live_input(12); in.N0 = 0;
        check(w::evaluate_fullocc(in).reason == R::NRange, "NRange: N0 == 0");
        in = live_input(12); in.N1 = 0;
        check(w::evaluate_fullocc(in).reason == R::NRange, "NRange: N1 == 0");
        in = live_input(12); in.N0 = 57; in.N1 = 72;  // 129 > 128
        check(w::evaluate_fullocc(in).reason == R::NRange, "NRange: N_tot > 128");
        in = live_input(12); in.N0 = 56; in.N1 = 72; in.M = 8;  // precedence: M is checked before N
        check(w::evaluate_fullocc(in).reason == R::MTooSmall, "reason precedence: M before N");
        in = live_input(12); in.K = 3072 + 8;
        check(w::evaluate_fullocc(in).reason == R::KNotTileMultiple, "KNotTileMultiple (K % 64 != 0)");
        in = live_input(12); in.K = 3072 - 64;
        check(w::evaluate_fullocc(in).eligible, "K = 3008 (47 full tiles) eligible");
        in = live_input(12); in.K = 0;
        check(w::evaluate_fullocc(in).reason == R::KNotTileMultiple, "K == 0 -> KNotTileMultiple");
        in = live_input(12); in.early_stop_nonnull = 1;
        check(w::evaluate_fullocc(in).reason == R::EarlyStop, "EarlyStop (d_early_stop != nullptr)");
        in = live_input(12); in.w0 |= 2u;
        check(w::evaluate_fullocc(in).reason == R::Misaligned, "Misaligned W0");
        in = live_input(12); in.w1 |= 8u;
        check(w::evaluate_fullocc(in).reason == R::Misaligned, "Misaligned W1");
        in = live_input(12); in.x |= 1u;
        check(w::evaluate_fullocc(in).reason == R::Misaligned, "Misaligned x");
        in = live_input(12); in.add_to_y = 1;
        check(w::evaluate_fullocc(in).reason == R::AddToY, "AddToY");
    }
    // N_tot not a multiple of 8 still maps (ceil) and the kernel masks g_row >= N_tot.
    {
        auto in = live_input(12); in.N0 = 25; in.N1 = 70;  // N_tot = 95
        const auto d = w::evaluate_fullocc(in);
        check(d.eligible && d.grid_x == 12, "N_tot = 95 -> grid_x = ceil(95/8) = 12 (last CTA row masked)");
    }
    std::printf("[T2] eligibility matrix: live B=4 M in {4,8,12}, 9..16 window, all %d reasons\n",
                static_cast<int>(R::AddToY));
}

// ---- [T3] -----------------------------------------------------------------------------------------
void test_64seed_bit_exact_parity() {
    namespace w = hf::nemochonk::w136c;
    constexpr int kSeeds = 64;
    int total_elements = 0;
    int total_bit_mismatch = 0;
    int total_double_mismatch = 0;
    int seeds_with_double_diff = 0;
    for (int seed = 1; seed <= kSeeds; ++seed) {
        Lcg r(static_cast<uint64_t>(seed) * 7919u + 13u);
        // Shapes: the live GDP pair at M=12 plus a few other eligible shapes.
        struct Shape { int M, N0, N1, K; };
        const Shape shapes[] = {
            {12, 24, 72, 3072},   // live B=4 m=3 pass
            {9, 24, 72, 3072},    // 9 rows (legacy m_cnt tail 1 in the 3rd CTA)
            {11, 24, 72, 3072},   // tail 3
            {16, 24, 72, 3072},   // window max (4 legacy CTAs)
            {10, 8, 120, 192},    // N_tot = 128 (NTILE=4), small K
            {13, 25, 70, 256},    // N_tot = 95 (ceil grid, masked last row group), K = 4 tiles
        };
        for (const Shape& sh : shapes) {
            const size_t w0_n = static_cast<size_t>(sh.N0) * sh.K;
            const size_t w1_n = static_cast<size_t>(sh.N1) * sh.K;
            const size_t x_n = static_cast<size_t>(sh.M) * sh.K;
            std::vector<uint16_t> W0(w0_n), W1(w1_n);
            std::vector<float> x(x_n);
            const int bucket = r.below(5);
            for (auto& b : W0) b = rand_bf16(r, bucket);
            for (auto& b : W1) b = rand_bf16(r, bucket);
            // x: FP32 in [-1,1] mostly, with occasional larger values
            for (auto& v : x) v = (r.below(16) == 0) ? r.uniform(-100.f, 100.f) : r.uniform(-1.f, 1.f);
            std::vector<float> y0L(static_cast<size_t>(sh.M) * sh.N0), y1L(static_cast<size_t>(sh.M) * sh.N1);
            std::vector<float> y0F(y0L.size()), y1F(y1L.size());
            std::vector<int> wcL, wcF;
            legacy_kernel_model(W0, sh.N0, y0L, W1, sh.N1, y1L, x, sh.M, sh.K, wcL);
            fullocc_kernel_model(W0, sh.N0, y0F, W1, sh.N1, y1F, x, sh.M, sh.K, wcF);
            // coverage: every (m, g_row) written exactly once by each mapping
            for (size_t i = 0; i < wcL.size(); ++i) {
                check(wcL[i] == 1, "legacy: every output written exactly once");
                check(wcF[i] == 1, "fullocc: every output written exactly once");
            }
            // bit-exact parity
            for (size_t i = 0; i < y0L.size(); ++i) {
                ++total_elements;
                if (f32_bits(y0L[i]) != f32_bits(y0F[i])) {
                    ++total_bit_mismatch;
                    if (total_bit_mismatch <= 5) std::printf("  y0 mismatch seed=%d idx=%zu %08x vs %08x\n", seed, i, f32_bits(y0L[i]), f32_bits(y0F[i]));
                }
            }
            for (size_t i = 0; i < y1L.size(); ++i) {
                ++total_elements;
                if (f32_bits(y1L[i]) != f32_bits(y1F[i])) {
                    ++total_bit_mismatch;
                    if (total_bit_mismatch <= 5) std::printf("  y1 mismatch seed=%d idx=%zu %08x vs %08x\n", seed, i, f32_bits(y1L[i]), f32_bits(y1F[i]));
                }
            }
            // teeth check: naive FP64 accumulation -> FP32 differs from the lane-ordered result on most
            // elements (proves the oracle is sensitive to reduction order; not a pass/fail criterion).
            int dbl_diff = 0;
            for (int m = 0; m < sh.M; ++m) {
                for (int g = 0; g < sh.N0 + sh.N1; ++g) {
                    const bool is_w1 = g >= sh.N0;
                    const int row = is_w1 ? g - sh.N0 : g;
                    const std::vector<uint16_t>& W = is_w1 ? W1 : W0;
                    double acc = 0.0;
                    const uint16_t* w_row = W.data() + static_cast<size_t>(row) * sh.K;
                    const float* x_row = x.data() + static_cast<size_t>(m) * sh.K;
                    for (int k = 0; k < sh.K; ++k) acc += static_cast<double>(w::bf16_bits_to_f32(w_row[k])) * static_cast<double>(x_row[k]);
                    const float naive = static_cast<float>(acc);
                    const float lane = is_w1 ? y1L[static_cast<size_t>(m) * sh.N1 + row] : y0L[static_cast<size_t>(m) * sh.N0 + row];
                    if (f32_bits(naive) != f32_bits(lane)) ++dbl_diff;
                }
            }
            total_double_mismatch += dbl_diff;
            if (dbl_diff > 0) ++seeds_with_double_diff;
        }
    }
    check(total_bit_mismatch == 0, "64-seed x 6 shapes: legacy vs fullocc BIT-EXACT (0-ULP)");
    std::printf("[T3] 64 seeds x 6 shapes: %d output floats, bit mismatches = %d (PASS = 0); "
                "teeth: naive-FP64 differs on %d / %d floats (seeds with diff: %d/%d)\n",
                total_elements, total_bit_mismatch, total_double_mismatch, total_elements,
                seeds_with_double_diff, kSeeds);
}

// ---- [T4] -----------------------------------------------------------------------------------------
void test_launch_accounting() {
    namespace w = hf::nemochonk::w136c;
    // Eligible: launches_saved must be TRUTHFULLY 0 (audit [C]: 0 collapsible launches around fused_h3).
    for (int M = 9; M <= 16; ++M) {
        const auto d = w::evaluate_fullocc(live_input(M));
        const auto a = w::account_dispatch(d);
        check(a.launches_saved == 0, "launches_saved == 0 (truthful; no 0-ULP-collapsible launch)");
        check(a.fullocc_dispatches == 1, "fullocc_dispatches == 1");
        check(a.ctas_before == static_cast<uint64_t>(w::cdiv_int(M, 4)), "ctas_before = ceil(M/4)");
        check(a.ctas_after == static_cast<uint64_t>(12 * M), "ctas_after = 12*M");
        check(a.fallbacks == 0, "no fallback when eligible");
    }
    // Flag OFF: nothing counted at all.
    {
        auto in = live_input(12); in.flag_on = 0;
        const auto a = w::account_dispatch(w::evaluate_fullocc(in));
        check(a.launches_saved == 0 && a.fullocc_dispatches == 0 && a.fallbacks == 0 && a.ctas_before == 0 && a.ctas_after == 0,
              "FlagOff: zero accounting");
    }
    // Flag ON + ineligible -> fallback (legacy dispatcher), still launches_saved == 0.
    {
        auto in = live_input(8);
        const auto a = w::account_dispatch(w::evaluate_fullocc(in));
        check(a.fallbacks == 1 && a.launches_saved == 0 && a.fullocc_dispatches == 0, "MTooSmall -> fallback");
        in = live_input(12); in.has_batch_pkt = 0;
        check(w::account_dispatch(w::evaluate_fullocc(in)).fallbacks == 1, "NotBatchPath -> fallback");
    }
    // Per-step ledger for the live B=4 flow (32 GDP layers x m=1,2,3 passes): m=1 (M=4) and m=2 (M=8)
    // take the legacy 96-CTA pair_splitk kernel (MTooSmall -> fallback), m=3 (M=12) takes fullocc.
    {
        uint64_t saved = 0, disp = 0, cb = 0, ca = 0, fb = 0;
        for (int layer = 0; layer < 32; ++layer) {
            for (int M : {4, 8, 12}) {
                const auto a = w::account_dispatch(w::evaluate_fullocc(live_input(M)));
                saved += a.launches_saved; disp += a.fullocc_dispatches; cb += a.ctas_before; ca += a.ctas_after; fb += a.fallbacks;
            }
        }
        check(saved == 0, "per-step launches_saved = 0 (32 layers x 3 passes)");
        check(disp == 32 && cb == 96 && ca == 4608, "per-step: 32 fullocc dispatches, 96 -> 4608 CTAs");
        check(fb == 64, "per-step: 64 fallbacks (m=1 + m=2 passes stay on the legacy 96-CTA kernel)");
        std::printf("[T4] per-step ledger (32 layers x {4,8,12}): launches_saved=%llu fullocc=%llu CTAs %llu -> %llu fallbacks=%llu\n",
                    static_cast<unsigned long long>(saved), static_cast<unsigned long long>(disp),
                    static_cast<unsigned long long>(cb), static_cast<unsigned long long>(ca),
                    static_cast<unsigned long long>(fb));
    }
}

// ---- [T5] -----------------------------------------------------------------------------------------
void test_telemetry() {
    namespace w = hf::nemochonk::w136c;
    w::LaunchCollapseTelemetry& t = w::telemetry();
    t.reset();
    check(t.enabled.load() == 0 && t.launches_saved.load() == 0 && t.decay_beta_fullocc_dispatches.load() == 0 &&
          t.decay_beta_fullocc_ctas_before.load() == 0 && t.decay_beta_fullocc_ctas_after.load() == 0 &&
          t.ineligible_fallbacks.load() == 0, "telemetry reset -> all zero");
    w::record_dispatch(w::evaluate_fullocc(live_input(12)));
    w::record_dispatch(w::evaluate_fullocc(live_input(12)));
    w::record_dispatch(w::evaluate_fullocc(live_input(8)));   // fallback
    w::record_dispatch(w::evaluate_fullocc(live_input(4)));   // fallback
    { auto in = live_input(12); in.flag_on = 0; w::record_dispatch(w::evaluate_fullocc(in)); }  // ignored
    check(t.launches_saved.load() == 0, "telemetry: launches_saved stays 0");
    check(t.decay_beta_fullocc_dispatches.load() == 2, "telemetry: 2 fullocc dispatches");
    check(t.decay_beta_fullocc_ctas_before.load() == 6, "telemetry: ctas_before = 2 x 3");
    check(t.decay_beta_fullocc_ctas_after.load() == 288, "telemetry: ctas_after = 2 x 144");
    check(t.ineligible_fallbacks.load() == 2, "telemetry: 2 fallbacks; FlagOff not counted");
    // /api/stats snapshot mirrors the same atomics (enabled is mirrored by stats() on first use).
    const auto& s = w::stats();
    check(s.decay_beta_fullocc_dispatches.load() == 2 && s.launches_saved.load() == 0, "stats() snapshot == telemetry");
    check(s.enabled.load() == (w::enabled() ? 1 : 0), "stats().enabled mirrors the env flag");
    t.reset();
    std::printf("[T5] telemetry record_dispatch + reset + stats() mirror (enabled=%d)\n", s.enabled.load());
}

// ---- [T6] -----------------------------------------------------------------------------------------
void test_flag_parser() {
    namespace w = hf::nemochonk::w136c;
    check(!w::parse_flag(nullptr), "parse_flag(nullptr) = false");
    check(!w::parse_flag(""), "parse_flag(\"\") = false");
    check(!w::parse_flag("0"), "0 -> false");
    check(!w::parse_flag("off"), "off -> false");
    check(!w::parse_flag("OFF"), "OFF -> false");
    check(!w::parse_flag("false"), "false -> false");
    check(!w::parse_flag("No"), "No -> false");
    check(w::parse_flag("1"), "1 -> true");
    check(w::parse_flag("on"), "on -> true");
    check(w::parse_flag("TRUE"), "TRUE -> true");
    check(w::parse_flag("yes"), "yes -> true");
    check(w::parse_flag("2"), "2 -> atoi != 0 -> true (resolve_bool_env semantics)");
    check(!w::parse_flag("00"), "00 -> atoi == 0 -> false");
    check(std::string_view(w::kEnvName) == "NEFON_B4_GDP_LAUNCH_COLLAPSE", "env name");
    std::printf("[T6] flag parser truth table (resolve_bool_env semantics)\n");
}

} // namespace

int main() {
    test_settings_registry();
    test_eligibility_matrix();
    test_64seed_bit_exact_parity();
    test_launch_accounting();
    test_telemetry();
    test_flag_parser();
    std::printf("w136_c_gdp_launch_collapse_cpu: %d checks, %d failures\n", g_checks, g_fails);
    std::fflush(stdout);
    return g_fails == 0 ? 0 : 1;
}
