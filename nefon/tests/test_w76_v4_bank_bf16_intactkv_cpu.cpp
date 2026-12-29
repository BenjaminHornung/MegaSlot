// Wave-76A Track 2 CPU verification test (ASan/UBSan safe, 0% GPU):
//   1. BF16 packing & transpose (0-bit lossless vs BF16 safetensors on disk!) + tok0_w_sum_f32
//   2. dim3(M, 12) tiled BF16 reentry, combine, and fused combine(m=2)+reentry(m=3) math vs FP32 ref
//      (including FP24 round-trip, pending_wr, fused_read/dual, micro_skip_tau, early_stop)
//   3. NEFON_PREFIX_FP_OVERRIDE strict 32-hex parser (valid lower/upper/mixed, rejects malformed)
//   4. graph_any_order.hpp parse_signature() proving all 5 new kernels are non-opaque (zero Arg::Opaque)
#include "graph_any_order.hpp"
#include "nemochonk_v4_nested_adapter.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace hf::nemochonk::v4_nested;

static int g_fail = 0;
static int g_checks = 0;
#define CHECK(cond, ...)                                                               \
    do {                                                                               \
        ++g_checks;                                                                    \
        if (!(cond)) {                                                                 \
            ++g_fail;                                                                  \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                           \
            std::printf(__VA_ARGS__);                                                  \
            std::printf("\n");                                                         \
        }                                                                              \
    } while (0)

static float rand_bf16_f32(std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    return bf16_u16_to_f32(f32_to_bf16_rne(dist(rng)));
}

static V4MicroBankHost make_synthetic_bf16_bank(uint32_t seed, float g_logit = 0.35f) {
    std::mt19937 rng(seed);
    V4MicroBankHost h{};
    h.loop_gate = g_logit;
    h.cross_stream = {0.0f, 0.03f, -0.02f, -0.01f, 0.0f, 0.04f, 0.02f, -0.03f, 0.0f};
    auto fill_bf16 = [&](std::vector<float>& v, size_t n, float s) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = rand_bf16_f32(rng, s);
    };
    fill_bf16(h.c_mlp0_w, 32 * 5, 0.05f);
    fill_bf16(h.c_mlp0_b, 32, 0.05f);
    fill_bf16(h.c_mlp2_w, 16 * 32, 0.05f);
    fill_bf16(h.c_mlp2_b, 16, 0.05f);
    fill_bf16(h.pair_emb, 8 * 16, 0.08f);
    fill_bf16(h.film_w, 6144 * 16, 0.02f);
    fill_bf16(h.film_b, 6144, 0.02f);
    fill_bf16(h.eta_w, 16, 0.05f);
    fill_bf16(h.eta_b, 1, 0.05f);
    fill_bf16(h.erase0_w_full, 16 * 9232, 0.012f);
    fill_bf16(h.erase0_b_raw, 16, 0.05f);
    fill_bf16(h.erase2_w, 9216 * 16, 0.015f);
    fill_bf16(h.erase2_b, 9216, 0.05f);
    fill_bf16(h.reentry_down_w_full, 8 * 9232, 0.012f);
    fill_bf16(h.reentry_up_w, 9216 * 8, 0.015f);
    fill_bf16(h.delta_down_w, 8 * 9216, 0.012f);
    fill_bf16(h.delta_up_w, 9216 * 8, 0.015f);
    fill_bf16(h.tok0_w_full, 16 * 18448, 0.010f);
    fill_bf16(h.tok0_b_raw, 16, 0.05f);
    fill_bf16(h.tok2_w, 9216 * 16, 0.015f);
    fill_bf16(h.tok2_b, 9216, 0.05f);
    detail::prefold_pass_m2(h);
    h.loaded = true;
    return h;
}

static void test_bf16_conversion_and_layout() {
    // Special values & exact round-trip for every BF16 bit pattern (except signaling NaN quietening).
    CHECK(f32_to_bf16_rne(0.0f) == 0x0000u, "+0.0f");
    CHECK(f32_to_bf16_rne(-0.0f) == 0x8000u, "-0.0f");
    CHECK(f32_to_bf16_rne(INFINITY) == 0x7F80u, "+inf");
    CHECK(f32_to_bf16_rne(-INFINITY) == 0xFF80u, "-inf");
    CHECK((f32_to_bf16_rne(NAN) & 0x7F80u) == 0x7F80u && (f32_to_bf16_rne(NAN) & 0x007Fu) != 0u, "nan");
    int rt_ok = 0;
    for (uint32_t b = 0; b <= 0xFFFFu; ++b) {
        const uint16_t raw = static_cast<uint16_t>(b);
        const bool is_nan = ((raw & 0x7F80u) == 0x7F80u) && ((raw & 0x007Fu) != 0u);
        if (is_nan) continue;
        const uint16_t back = f32_to_bf16_rne(bf16_u16_to_f32(raw));
        if (back == raw) ++rt_ok;
    }
    CHECK(rt_ok == (65536 - 254), "all non-NaN BF16 patterns round-trip 0-bit lossless: %d", rt_ok);

    // FP24 round-trip exactness
    const float fp24_vals[] = {0.0f, -0.0f, 1.0f, -3.5f, 1e-6f, 1e6f, 1e38f, -1e38f};
    for (float x : fp24_vals) {
        uint16_t hi = 0;
        uint8_t lo = 0;
        pack24(x, hi, lo);
        const float y = unpack24(hi, lo);
        CHECK(std::isfinite(y), "FP24 finite saturation for %g", x);
        if (std::fabs(x) <= 1e30f && x != 0.0f) {
            CHECK(std::fabs(y - x) <= std::fabs(x) * 1e-4f, "FP24 rel err for %g got %g", x, y);
        }
    }

    // Tmp layout alignment & non-overlap checks
    for (int mr : {1, 2, 4, 8, 256}) {
        const V4Bf16TmpLayout l = compute_v4_bf16_tmp_layout(mr);
        CHECK((l.off_done & 255u) == 0 && (l.off_part & 255u) == 0 &&
              (l.off_norm & 255u) == 0 && (l.off_va & 255u) == 0 && (l.off_vb & 255u) == 0,
              "256B align for mr=%d", mr);
        CHECK(l.off_done + size_t(mr) * sizeof(int32_t) <= l.off_part, "done<=part");
        CHECK(l.off_part + size_t(mr) * kBf16Tiles * kBf16PartStride * sizeof(float) <= l.off_norm, "part<=norm");
        CHECK(l.off_norm + size_t(mr) * kBf16Tiles * kBf16NormStride * sizeof(float) <= l.off_va, "norm<=va");
        CHECK(l.off_va + size_t(mr) * kFlatDim * sizeof(float) <= l.off_vb, "va<=vb");
        CHECK(l.off_vb + size_t(mr) * kFlatDim * sizeof(float) <= l.total_bytes, "vb<=total");
    }
    const V4Bf16TmpLayout l4 = compute_v4_bf16_tmp_layout(4);
    std::printf("bf16 tmp layout (M=4): %zu B (%.1f KiB)\n", l4.total_bytes, double(l4.total_bytes) / 1024.0);
}

static void test_real_stage15_bf16_lossless() {
    const char* path = "/mnt/models/adapters/v4_step232_stage15_halt/stage15_halt_adapter.safetensors";
    std::ifstream probe(path, std::ios::binary);
    if (!probe.good()) {
        std::printf("stage15_halt_adapter.safetensors not found; skipping real-checkpoint test\n");
        return;
    }
    probe.close();

    V4MicroBankHost h;
    std::string err;
    CHECK(load_v4_bank_micro_safetensors(path, h, &err), "load stage15: %s", err.c_str());
    CHECK(h.meta.source_dtype == "bfloat16", "stage15 source_dtype=%s", h.meta.source_dtype.c_str());

    V4BankMicroBf16Host bw;
    CHECK(pack_v4_bank_micro_bf16_host(h, bw, &err), "pack bf16: %s", err.c_str());

    // Confirm 0-bit lossless round-trip on all 7 BF16 matrices and exact tok0_w_sum_f32!
    auto check_row = [&](const char* name, const std::vector<float>& f32, const std::vector<uint16_t>& u16) {
        size_t diff = 0;
        for (size_t i = 0; i < f32.size(); ++i) {
            if (bf16_u16_to_f32(u16[i]) != f32[i]) ++diff;
        }
        CHECK(diff == 0, "%s: %zu elements changed after BF16 pack!", name, diff);
    };
    auto check_tr = [&](const char* name, const std::vector<float>& f32, int R, const std::vector<uint16_t>& u16_t) {
        size_t diff = 0;
        for (int idx = 0; idx < kFlatDim; ++idx) {
            for (int r = 0; r < R; ++r) {
                if (bf16_u16_to_f32(u16_t[size_t(r) * kFlatDim + idx]) != f32[size_t(idx) * R + r]) ++diff;
            }
        }
        CHECK(diff == 0, "%s: %zu transposed elements changed after BF16 pack!", name, diff);
    };
    check_row("erase0_w", h.erase0_w, bw.erase0_w);
    check_row("reentry_down_w", h.reentry_down_w, bw.reentry_down_w);
    check_row("delta_down_w", h.delta_down_w, bw.delta_down_w);
    check_tr("erase2_w_t", h.erase2_w, kMicroHid, bw.erase2_w_t);
    check_tr("reentry_up_w_t", h.reentry_up_w, kMicroRank, bw.reentry_up_w_t);
    check_tr("delta_up_w_t", h.delta_up_w, kMicroRank, bw.delta_up_w_t);
    check_tr("tok2_w_t", h.tok2_w, kMicroHid, bw.tok2_w_t);

    size_t t0_diff = 0;
    for (int r = 0; r < kMicroHid; ++r) {
        for (int idx = 0; idx < kFlatDim; ++idx) {
            const float want = h.tok0_w[size_t(r) * (2 * kFlatDim) + idx] +
                               h.tok0_w[size_t(r) * (2 * kFlatDim) + kFlatDim + idx];
            if (bw.tok0_w_sum_f32[size_t(r) * kFlatDim + idx] != want) ++t0_diff;
        }
    }
    CHECK(t0_diff == 0, "tok0_w_sum_f32 exact match: %zu diffs", t0_diff);
    std::printf("real stage15_halt_adapter: 0-bit lossless across all 7 BF16 matrices + exact tok0_w_sum_f32!\n");
}

static void test_math_vs_fp32_and_fusion() {
    const V4MicroBankHost h = make_synthetic_bf16_bank(20261229u);
    V4BankMicroBf16Host bw;
    std::string err;
    CHECK(pack_v4_bank_micro_bf16_host(h, bw, &err), "pack synthetic bf16: %s", err.c_str());
    CHECK(!h.pass_m3.erase0_b_folded.empty(), "m3 constants prefolded");

    constexpr int M = 4;
    constexpr int ps = 3;
    std::mt19937 rng(77u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> p_in(M * kFlatDim), p_ref(M * kFlatDim), p_bf16(M * kFlatDim);
    std::vector<uint16_t> hi_in(M * kFlatDim), hi_bf16(M * kFlatDim), hi_ref(M * kFlatDim);
    std::vector<uint8_t> lo_in(M * kFlatDim), lo_bf16(M * kFlatDim), lo_ref(M * kFlatDim);
    for (int i = 0; i < M * kFlatDim; ++i) {
        pack24(dist(rng), hi_in[i], lo_in[i]);
        p_in[i] = unpack24(hi_in[i], lo_in[i]);
    }

    // 1. Reentry m=2: BF16 tiled dim3(M, 12) vs FP32 ref_prepare_micro_m2_f32 (with FP24 output rounding)
    p_ref = p_in;
    ref_prepare_micro_m2_f32(h, ps, M, p_in.data(), p_in.data(), p_ref.data());
    for (int i = 0; i < M * kFlatDim; ++i) pack24(p_ref[i], hi_ref[i], lo_ref[i]);

    std::vector<float> rl1(3, 0.2f), nw1(kDim, 1.0f), rl2(3, -0.4f), nw2(kDim, 1.0f);
    for (int d = 0; d < kDim; ++d) { nw1[d] = 0.8f + 0.0001f * d; nw2[d] = 1.1f - 0.0001f * d; }
    rl1 = {0.1f, -0.3f, 0.5f};
    rl2 = {-0.2f, 0.4f, -0.1f};
    std::vector<float> mix_bf16(M * kDim, 0.0f), mix_chk(M * kDim, 0.0f);
    ref_v4_bf16_reentry_t12_fp24(
        h, bw, 2, ps, M, hi_in.data(), lo_in.data(), p_bf16.data(), hi_bf16.data(), lo_bf16.data(),
        rl1.data(), nw1.data(), mix_bf16.data(), kRmsEps);

    float max_re = 0.0f;
    size_t re_gt_1ulp = 0;
    for (int i = 0; i < M * kFlatDim; ++i) {
        const float a = unpack24(hi_bf16[i], lo_bf16[i]);
        const float b = unpack24(hi_ref[i], lo_ref[i]);
        const float d = std::fabs(a - b);
        max_re = std::max(max_re, d);
        if (d > std::ldexp(std::max(1.0f, std::fabs(b)), -15)) ++re_gt_1ulp;
    }
    // 1 ULP of FP24 at |b| in [1, 2) is 2^-15 = 3.0517578e-5; FMA contraction in -O3 can flip 1-ULP boundary ties.
    CHECK(re_gt_1ulp == 0 && max_re <= 3.1e-5f,
          "reentry t12 BF16 vs FP32 ref max_abs=%g gt_1ulp=%zu", max_re, re_gt_1ulp);
    // Exact check of fused read against standalone FP24 read
    float r1_sig[3] = {
        bf16_cpu_detail::sigmoid_f32(rl1[0]),
        bf16_cpu_detail::sigmoid_f32(rl1[1]),
        bf16_cpu_detail::sigmoid_f32(rl1[2])
    };
    for (int m = 0; m < M; ++m) {
        bf16_cpu_detail::fused_read_cpu(hi_bf16.data(), lo_bf16.data(), m, r1_sig, nw1.data(), mix_chk.data(),
                                        nullptr, nullptr, nullptr, kRmsEps);
    }
    float max_rd = 0.0f;
    for (int i = 0; i < M * kDim; ++i) max_rd = std::max(max_rd, std::fabs(mix_bf16[i] - mix_chk[i]));
    CHECK(max_rd == 0.0f, "reentry fused_read 0-ULP mismatch: %g", max_rd);

    // 2. Combine m=2: BF16 tiled dim3(M, 12) vs FP32 ref_combine_micro_m2_f32
    std::vector<float> cand(M * kFlatDim), out_ref(M * kFlatDim);
    std::vector<uint16_t> c_hi(M * kFlatDim), oref_hi(M * kFlatDim);
    std::vector<uint8_t> c_lo(M * kFlatDim), oref_lo(M * kFlatDim);
    for (int i = 0; i < M * kFlatDim; ++i) {
        pack24(p_in[i] + 0.15f * dist(rng), c_hi[i], c_lo[i]);
        cand[i] = unpack24(c_hi[i], c_lo[i]);
    }
    ref_combine_micro_m2_f32(h, ps, M, p_in.data(), cand.data(), p_in.data(), out_ref.data());
    for (int i = 0; i < M * kFlatDim; ++i) pack24(out_ref[i], oref_hi[i], oref_lo[i]);

    std::vector<float> out1(M * kDim, 0.0f), out2(M * kDim, 0.0f);
    std::vector<uint8_t> skip_m2(M, 9u);
    auto c2_hi = c_hi;
    auto c2_lo = c_lo;
    ref_v4_bf16_combine_t12_fp24(
        h, bw, 2, ps, M, p_in.data(), c2_hi.data(), c2_lo.data(),
        0.0f, skip_m2.data(), rl1.data(), nw1.data(), out1.data(), rl2.data(), nw2.data(), out2.data(), kRmsEps);
    float max_cb = 0.0f;
    size_t cb_gt_1ulp = 0;
    for (int i = 0; i < M * kFlatDim; ++i) {
        const float a = unpack24(c2_hi[i], c2_lo[i]);
        const float b = unpack24(oref_hi[i], oref_lo[i]);
        const float d = std::fabs(a - b);
        max_cb = std::max(max_cb, d);
        if (d > std::ldexp(std::max(1.0f, std::fabs(b)), -15)) ++cb_gt_1ulp;
    }
    CHECK(cb_gt_1ulp == 0 && max_cb <= 1.6e-5f,
          "combine t12 BF16 vs FP32 ref max_abs=%g gt_1ulp=%zu", max_cb, cb_gt_1ulp);

    // 3. Fused combine(m=2) + reentry(m=3) vs sequential unfused combine(m=2) -> snapshot -> reentry(m=3)
    auto seq_hi = c_hi;
    auto seq_lo = c_lo;
    std::vector<float> seq_p3(M * kFlatDim, 0.0f), seq_mix(M * kDim, 0.0f);
    std::vector<uint8_t> seq_skip(M, 9u);
    ref_v4_bf16_combine_t12_fp24(h, bw, 2, ps, M, p_in.data(), seq_hi.data(), seq_lo.data(),
                                 0.0f, seq_skip.data());
    ref_v4_bf16_reentry_t12_fp24(h, bw, 3, ps, M, seq_hi.data(), seq_lo.data(), seq_p3.data(),
                                 seq_hi.data(), seq_lo.data(), rl1.data(), nw1.data(), seq_mix.data(), kRmsEps);

    auto fus_hi = c_hi;
    auto fus_lo = c_lo;
    std::vector<float> fus_p3(M * kFlatDim, 0.0f), fus_mix(M * kDim, 0.0f);
    std::vector<uint8_t> fus_skip(M, 9u);
    ref_v4_bf16_combine_t12_fp24(h, bw, 2, ps, M, p_in.data(), fus_hi.data(), fus_lo.data(),
                                 0.0f, fus_skip.data(), rl1.data(), nw1.data(), fus_mix.data(),
                                 nullptr, nullptr, nullptr, kRmsEps,
                                 nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr,
                                 /*fuse_next_reentry_m3=*/true, fus_p3.data());

    CHECK(fus_hi == seq_hi && fus_lo == seq_lo && fus_p3 == seq_p3 && fus_mix == seq_mix && fus_skip == seq_skip,
          "fused combine(m=2)+reentry(m=3) must be 0-ULP bit-exact vs unfused!");

    // 4. micro_skip_tau=1.0 skips combine cleanly in both fused & unfused paths
    auto sk_hi = c_hi;
    auto sk_lo = c_lo;
    std::vector<uint8_t> sk_flags(M, 0u);
    std::vector<float> sk_p3(M * kFlatDim, 0.0f), sk_mix(M * kDim, 0.0f);
    ref_v4_bf16_combine_t12_fp24(h, bw, 2, ps, M, p_in.data(), sk_hi.data(), sk_lo.data(),
                                 1.0f, sk_flags.data(), rl1.data(), nw1.data(), sk_mix.data(),
                                 nullptr, nullptr, nullptr, kRmsEps,
                                 nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr,
                                 /*fuse_next_reentry_m3=*/true, sk_p3.data());
    for (int m = 0; m < M; ++m) CHECK(sk_flags[m] == 1u, "skip flag set for m=%d", m);
    CHECK(sk_p3 == p_in, "skip_tau=1.0 restores exact P_in into P_m3");

    // 5. early_stop=1 with pending_wr in reentry + fused_dual read in combine
    std::vector<float> upd1(M * kDim, 0.125f), wl(3, 0.1f), retl(3, -0.2f);
    const int32_t es_on = 1;
    auto es_hi = hi_in;
    auto es_lo = lo_in;
    std::vector<float> es_p(M * kFlatDim, -123.0f), es_mix(M * kDim, -456.0f);
    ref_v4_bf16_reentry_t12_fp24(h, bw, 2, ps, M, hi_in.data(), lo_in.data(), es_p.data(),
                                 es_hi.data(), es_lo.data(), rl1.data(), nw1.data(), es_mix.data(), kRmsEps,
                                 upd1.data(), nullptr, wl.data(), retl.data(), 0.5f, &es_on);
    CHECK(es_p[0] == -123.0f && es_mix[0] == -456.0f, "early_stop skips P_out/d_mixed_out");
    CHECK(es_hi != hi_in || es_lo != lo_in, "early_stop with pending_wr flushes qout");

    auto esc_hi = c_hi;
    auto esc_lo = c_lo;
    std::vector<float> es_o1(M * kDim, 0.0f), es_o2(M * kDim, 0.0f);
    ref_v4_bf16_combine_t12_fp24(h, bw, 2, ps, M, p_in.data(), esc_hi.data(), esc_lo.data(),
                                 0.0f, nullptr, rl1.data(), nw1.data(), es_o1.data(),
                                 rl2.data(), nw2.data(), es_o2.data(), kRmsEps,
                                 upd1.data(), nullptr, wl.data(), retl.data(), 0.5f, &es_on);
    CHECK(esc_hi == c_hi && esc_lo == c_lo, "combine early_stop preserves q==X_1 untouched");
    std::vector<float> es_o1_chk(M * kDim, 0.0f), es_o2_chk(M * kDim, 0.0f);
    float r2_sig[3] = {
        bf16_cpu_detail::sigmoid_f32(rl2[0]),
        bf16_cpu_detail::sigmoid_f32(rl2[1]),
        bf16_cpu_detail::sigmoid_f32(rl2[2])
    };
    for (int m = 0; m < M; ++m) {
        bf16_cpu_detail::fused_read_cpu(c_hi.data(), c_lo.data(), m, r1_sig, nw1.data(), es_o1_chk.data(),
                                        r2_sig, nw2.data(), es_o2_chk.data(), kRmsEps);
    }
    CHECK(es_o1 == es_o1_chk && es_o2 == es_o2_chk, "combine early_stop still emits exact dual read on X_1");
    std::printf("tiled dim3(M,12) BF16 math: reentry max_abs=%.3e combine max_abs=%.3e fused c2+r3=0-ULP\n",
                max_re, max_cb);
}

static void test_prefix_fp_override_parser() {
    using hf::nemochonk::parse_prefix_fp_override_hex32;
    uint64_t hi = 0xDEADu, lo = 0xBEEFu;
    CHECK(parse_prefix_fp_override_hex32("0123456789abcdeffedcba9876543210", hi, lo) &&
          hi == 0x0123456789abcdefULL && lo == 0xfedcba9876543210ULL, "lower hex");
    CHECK(parse_prefix_fp_override_hex32("ABCDEF01234567890011223344556677", hi, lo) &&
          hi == 0xabcdef0123456789ULL && lo == 0x0011223344556677ULL, "upper hex");
    CHECK(parse_prefix_fp_override_hex32("DeAdBeEf00112233CaFeBaBe44556677", hi, lo) &&
          hi == 0xdeadbeef00112233ULL && lo == 0xcafebabe44556677ULL, "mixed hex");
    CHECK(parse_prefix_fp_override_hex32("00000000000000000000000000000000", hi, lo) &&
          hi == 0ULL && lo == 0ULL, "all zeros");
    CHECK(parse_prefix_fp_override_hex32("FFFFFFFFFFFFFFFFffffffffffffffff", hi, lo) &&
          hi == ~0ULL && lo == ~0ULL, "all Fs");

    const char* bad[] = {
        nullptr,
        "",
        "0123456789abcdeffedcba987654321",    // 31 chars
        "0123456789abcdeffedcba98765432100",  // 33 chars
        "0x0123456789abcdeffedcba98765432",   // 0x prefix
        " 0123456789abcdeffedcba9876543210",  // leading space
        "0123456789abcdeffedcba9876543210 ",  // trailing space
        "0123456789abcdefgdcba98765432100",   // 'g'
        "0123456789abcdefGdcba98765432100",   // 'G'
        "0123456789abcdef:dcba98765432100",   // ':'
        "0123456789abcdef-dcba98765432100",   // '-'
    };
    for (const char* s : bad) {
        hi = 0x1111ULL;
        lo = 0x2222ULL;
        CHECK(!parse_prefix_fp_override_hex32(s, hi, lo) && hi == 0x1111ULL && lo == 0x2222ULL,
              "rejected malformed '%s'", s ? s : "(null)");
    }
    std::printf("NEFON_PREFIX_FP_OVERRIDE parser: all valid & malformed cases passed\n");
}

static void test_graph_any_order_signatures() {
    using namespace hf::any_order;
    const char* sigs[] = {
        "void hf::nemochonk::v4_nested::dev_detail::v4_bf16_reentry_s1_t12_kernel<true>("
        "hf::nemochonk::v4_nested::FP24Planes, float*, unsigned short const*, unsigned short const*, "
        "float*, float const*, float const*, float const*, float const*, float, int const*)",

        "void hf::nemochonk::v4_nested::dev_detail::v4_bf16_reentry_s2_t12_kernel<true, true>("
        "hf::nemochonk::v4_nested::FP24Planes, float const*, hf::nemochonk::v4_nested::FP24Planes, "
        "float const*, float*, float*, float*, int*, float const*, float const*, "
        "unsigned short const*, unsigned short const*, float const*, float, float, int, "
        "float const*, float const*, float*, float, float const*, float const*, float const*, "
        "float const*, float, int const*)",

        "void hf::nemochonk::v4_nested::dev_detail::v4_bf16_combine_s1_t12_kernel<true>("
        "float const*, hf::nemochonk::v4_nested::FP24Planes, unsigned short const*, float const*, "
        "float*, float const*, float const*, float const*, float const*, float, int const*)",

        "void hf::nemochonk::v4_nested::dev_detail::v4_bf16_combine_s2_t12_kernel<true, true, true, true>("
        "float const*, hf::nemochonk::v4_nested::FP24Planes, float const*, float*, float*, float*, "
        "int*, float const*, float const*, float const*, unsigned short const*, float const*, "
        "unsigned short const*, float const*, float const*, float, int, float, unsigned char*, "
        "float const*, float const*, float*, float const*, float const*, float*, float, bool, "
        "float const*, float const*, float const*, float const*, float, int const*)",

        "void hf::nemochonk::v4_nested::dev_detail::v4_bf16_combine_epi_reentry_s1_t12_kernel("
        "float*, float const*, float const*, float const*, unsigned short const*, unsigned short const*, "
        "float const*, float, int, float, unsigned char*, float*, int const*)",
    };
    for (const char* d : sigs) {
        const Signature s = parse_signature(d);
        CHECK(!s.opaque && !s.uses_globals && s.bank_arg == -1,
              "signature non-opaque check failed (opaque=%d globals=%d bank=%d): %s",
              s.opaque ? 1 : 0, s.uses_globals ? 1 : 0, s.bank_arg, d);
        for (size_t i = 0; i < s.args.size(); ++i) {
            CHECK(s.args[i] != Arg::Opaque, "arg %zu is Opaque in %s", i, d);
        }
    }
    std::printf("graph_any_order: all 5 new V4 BF16 kernel signatures classify with known=true (0 Arg::Opaque)\n");
}

int main() {
    test_bf16_conversion_and_layout();
    test_real_stage15_bf16_lossless();
    test_math_vs_fp32_and_fusion();
    test_prefix_fp_override_parser();
    test_graph_any_order_signatures();
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
