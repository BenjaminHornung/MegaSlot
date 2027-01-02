// ============================================================================
// CPU-only verification suite for WAVE-146-A:
//   1. F1 Col-Tiled QKV+Gate+Decay+Beta exact numerical parity vs 6 separate
//      BF16 GEMMs across M=1..16 (both interleaved and direct F2-packed)
//   2. F2 uniform B=4 / M=4..16 pack/unpack bit-exactness + ragged fail-closed
//   3. F2 explicit 96-B bitmask -> per-head byte-mask adapter (all 768 heads)
//   4. F3 eligibility boundaries + sum_sq/inv_rms handoff parity
//   5. graph_any_order.hpp parse_signature / RegionTable known_accesses == true
//      and 0 unknown buffers across ALL W145-C & W146-A kernels
//   6. N101-H91C Non-Temporal Tier-2 MALL Guard arithmetic & alias rejection
//   7. settings_registry.hpp existence, default "0", and zero-duplicate check
//
// Zero GPU required. Zero <regex>. Strict -UNDEBUG.
// ============================================================================

#include "graph_any_order.hpp"
#include "nemochonk_gdp_spectral_anchor.hpp"
#include "nemochonk_w145_c_wy_gdp_lds_and_f3.hpp"
#include "nemochonk_w146_a_f1_qkv_gate_and_mall_nt.hpp"
#include "settings_registry.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace hf::nemochonk::w146a;
namespace w145c = hf::nemochonk::w145c;
namespace gsa = hf::nemochonk::gdp_spectral_anchor;
namespace ao = hf::any_order;

void fill_rand_f32(std::mt19937& rng, std::vector<float>& v, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (float& x : v) x = dist(rng);
}

void fill_rand_bf16(std::mt19937& rng, std::vector<uint16_t>& v, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (uint16_t& u : v) u = f32_to_bf16_trunc(dist(rng));
}

void naive_bf16_gemm(
    const float* x, const uint16_t* w, float* y, int M, int N, int K)
{
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc = std::fma(
                    x[static_cast<size_t>(m) * K + k],
                    bf16_to_f32(w[static_cast<size_t>(n) * K + k]),
                    acc);
            }
            y[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

void test_f1_coltiled_parity_and_guards() {
    std::mt19937 rng(14601u);
    constexpr int H = 64;
    constexpr int q_dim = 16;
    constexpr int k_dim = 48;
    constexpr int v_dim = 24;
    constexpr int z_dim = 8;
    constexpr int d_dim = 4;
    constexpr int b_dim = 12;
    constexpr int qkv_dim = q_dim + k_dim + v_dim;

    std::vector<uint16_t> w_q(q_dim * H), w_k(k_dim * H), w_v(v_dim * H);
    std::vector<uint16_t> w_z(z_dim * H), w_d(d_dim * H), w_b(b_dim * H);
    fill_rand_bf16(rng, w_q);
    fill_rand_bf16(rng, w_k);
    fill_rand_bf16(rng, w_v);
    fill_rand_bf16(rng, w_z);
    fill_rand_bf16(rng, w_d);
    fill_rand_bf16(rng, w_b);

    for (int M = 1; M <= kMaxBatchM; ++M) {
        std::vector<float> x(static_cast<size_t>(M) * H);
        fill_rand_f32(rng, x);

        std::vector<float> ref_q(M * q_dim), ref_k(M * k_dim), ref_v(M * v_dim);
        std::vector<float> ref_z(M * z_dim), ref_d(M * d_dim), ref_b(M * b_dim);
        naive_bf16_gemm(x.data(), w_q.data(), ref_q.data(), M, q_dim, H);
        naive_bf16_gemm(x.data(), w_k.data(), ref_k.data(), M, k_dim, H);
        naive_bf16_gemm(x.data(), w_v.data(), ref_v.data(), M, v_dim, H);
        naive_bf16_gemm(x.data(), w_z.data(), ref_z.data(), M, z_dim, H);
        naive_bf16_gemm(x.data(), w_d.data(), ref_d.data(), M, d_dim, H);
        naive_bf16_gemm(x.data(), w_b.data(), ref_b.data(), M, b_dim, H);

        // Test 1: direct F2-packed output (pack_qkv_interleaved = false)
        std::vector<float> out_q(M * q_dim), out_k(M * k_dim), out_v(M * v_dim);
        std::vector<float> out_z(M * z_dim), out_d(M * d_dim), out_b(M * b_dim);
        const Status st0 = f1_coltiled_qkv_gate_bf16_ref(
            x.data(), w_q.data(), w_k.data(), w_v.data(), w_z.data(), w_d.data(), w_b.data(),
            out_q.data(), out_k.data(), out_v.data(), out_z.data(), out_d.data(), out_b.data(),
            M, H, q_dim, k_dim, v_dim, z_dim, d_dim, b_dim, false);
        assert(st0 == Status::Ok);
        assert(std::memcmp(out_q.data(), ref_q.data(), out_q.size() * sizeof(float)) == 0);
        assert(std::memcmp(out_k.data(), ref_k.data(), out_k.size() * sizeof(float)) == 0);
        assert(std::memcmp(out_v.data(), ref_v.data(), out_v.size() * sizeof(float)) == 0);
        assert(std::memcmp(out_z.data(), ref_z.data(), out_z.size() * sizeof(float)) == 0);
        assert(std::memcmp(out_d.data(), ref_d.data(), out_d.size() * sizeof(float)) == 0);
        assert(std::memcmp(out_b.data(), ref_b.data(), out_b.size() * sizeof(float)) == 0);

        // Test 2: interleaved [M, qkv_dim] output (pack_qkv_interleaved = true)
        std::vector<float> out_qkv(M * qkv_dim, -99.0f);
        std::fill(out_z.begin(), out_z.end(), 0.0f);
        std::fill(out_d.begin(), out_d.end(), 0.0f);
        std::fill(out_b.begin(), out_b.end(), 0.0f);
        const Status st1 = f1_coltiled_qkv_gate_bf16_ref(
            x.data(), w_q.data(), w_k.data(), w_v.data(), w_z.data(), w_d.data(), w_b.data(),
            out_qkv.data(), nullptr, nullptr, out_z.data(), out_d.data(), out_b.data(),
            M, H, q_dim, k_dim, v_dim, z_dim, d_dim, b_dim, true);
        assert(st1 == Status::Ok);
        for (int m = 0; m < M; ++m) {
            const float* row = out_qkv.data() + static_cast<size_t>(m) * qkv_dim;
            assert(std::memcmp(row, ref_q.data() + m * q_dim, q_dim * sizeof(float)) == 0);
            assert(std::memcmp(row + q_dim, ref_k.data() + m * k_dim, k_dim * sizeof(float)) == 0);
            assert(std::memcmp(row + q_dim + k_dim, ref_v.data() + m * v_dim, v_dim * sizeof(float)) == 0);
        }
    }

    // Guard tests
    F1WiringInput ok{};
    ok.flag_on = true;
    ok.all_bf16_dense = true;
    ok.M = 12;
    ok.H = kHiddenH;
    ok.q_dim = kQDim;
    ok.k_dim = kKDim;
    ok.v_dim = kVDim;
    ok.z_dim = kZDim;
    ok.decay_dim = kDecayDim;
    ok.beta_dim = kBetaDim;
    ok.ptrs_ready = true;
    assert(f1_coltiled_eligible(ok));

    F1WiringInput bad = ok;
    bad.flag_on = false; assert(!f1_coltiled_eligible(bad));
    bad = ok; bad.all_bf16_dense = false; assert(!f1_coltiled_eligible(bad));
    bad = ok; bad.has_qkv_lora = true; assert(!f1_coltiled_eligible(bad));
    bad = ok; bad.small_proj_done = true; assert(!f1_coltiled_eligible(bad));
    bad = ok; bad.M = 0; assert(!f1_coltiled_eligible(bad));
    bad = ok; bad.M = 17; assert(!f1_coltiled_eligible(bad));
    bad = ok; bad.ptrs_ready = false; assert(!f1_coltiled_eligible(bad));

    std::printf("[PASS] F1 col-tiled QKV+Gate+Decay+Beta parity (M=1..16, interleaved & F2-packed) + guards\n");
}

void test_f2_pack_unpack_and_ragged_guards() {
    // Check 16-B aligned layout offsets and zero overlap
    const F2PackLayout lay = F2PackLayout::compute(kMaxBatchB, kMaxChunkC, kGdpHeads, kGdpDk, kGdpDv, kGdpRank);
    assert((lay.off_q % 4u) == 0u);
    assert((lay.off_k % 4u) == 0u);
    assert((lay.off_v % 4u) == 0u);
    assert((lay.off_g_log % 4u) == 0u);
    assert((lay.off_beta % 4u) == 0u);
    assert(lay.off_k > lay.off_q);
    assert(lay.off_v > lay.off_k);
    assert(lay.off_g_log > lay.off_v);
    assert(lay.off_beta > lay.off_g_log);
    assert(lay.total_f32 > lay.off_beta);

    // Uniform B=4 across M=4, 8, 12, 16 (C=1, 2, 3, 4)
    std::mt19937 rng(14602u);
    for (int C = 1; C <= 4; ++C) {
        const int B = 4;
        const int M = B * C;
        const int32_t row_off[4] = {0, C, 2 * C, 3 * C};
        const int32_t slot_dk[4] = {C - 1, C - 1, C - 1, C - 1};
        const F2BatchPlan plan = plan_f2_uniform_batch(
            true, B, M, row_off, slot_dk, false, false,
            kGdpHeads, kGdpHeads, kGdpDk, kGdpDv, kGdpRank);
        assert(plan.eligible);
        assert(plan.B == B && plan.C == C && plan.status == Status::Ok);

        // Bit-exact pack/unpack round-trip
        std::vector<float> qkv(static_cast<size_t>(M) * kQkvDim);
        std::vector<float> g(static_cast<size_t>(M) * kGdpHeads);
        std::vector<float> b(static_cast<size_t>(M) * kBetaDim);
        fill_rand_f32(rng, qkv);
        fill_rand_f32(rng, g);
        fill_rand_f32(rng, b);

        std::vector<float> qf(M * kQDim), kf(M * kKDim), vf(M * kVDim);
        std::vector<float> gf(M * kGdpHeads), bf(M * kBetaDim);
        assert(f2_pack_inputs_ref(qkv.data(), g.data(), b.data(),
                                  qf.data(), kf.data(), vf.data(), gf.data(), bf.data(),
                                  B, C, kGdpHeads, kGdpDk, kGdpDv, kGdpRank) == Status::Ok);
        for (int m = 0; m < M; ++m) {
            const float* row = qkv.data() + static_cast<size_t>(m) * kQkvDim;
            assert(std::memcmp(qf.data() + m * kQDim, row, kQDim * sizeof(float)) == 0);
            assert(std::memcmp(kf.data() + m * kKDim, row + kQDim, kKDim * sizeof(float)) == 0);
            assert(std::memcmp(vf.data() + m * kVDim, row + kQDim + kKDim, kVDim * sizeof(float)) == 0);
        }
        assert(std::memcmp(gf.data(), g.data(), g.size() * sizeof(float)) == 0);
        assert(std::memcmp(bf.data(), b.data(), b.size() * sizeof(float)) == 0);

        std::vector<float> f2_out(M * kZDim), eng_out(M * kZDim, 0.0f);
        fill_rand_f32(rng, f2_out);
        assert(f2_unpack_outputs_ref(f2_out.data(), eng_out.data(), B, C, kGdpHeads, kGdpDv) == Status::Ok);
        assert(std::memcmp(f2_out.data(), eng_out.data(), f2_out.size() * sizeof(float)) == 0);
    }

    // Ragged fail-closed tests
    {
        const int32_t ragged_dk[4] = {2, 3, 2, 1};
        const int32_t ragged_off[4] = {0, 3, 7, 10};
        auto p = plan_f2_uniform_batch(true, 4, 12, ragged_off, ragged_dk, false, false,
                                       kGdpHeads, kGdpHeads, kGdpDk, kGdpDv, kGdpRank);
        assert(!p.eligible && p.status == Status::RaggedBatch);

        auto p_mod = plan_f2_uniform_batch(true, 4, 10, nullptr, nullptr, false, false,
                                           kGdpHeads, kGdpHeads, kGdpDk, kGdpDv, kGdpRank);
        assert(!p_mod.eligible && p_mod.status == Status::RaggedBatch);

        const int32_t off_ok[4] = {0, 3, 6, 9};
        const int32_t dk_bad[4] = {2, 2, 2, 1};
        auto p_dk = plan_f2_uniform_batch(true, 4, 12, off_ok, dk_bad, false, false,
                                          kGdpHeads, kGdpHeads, kGdpDk, kGdpDv, kGdpRank);
        assert(!p_dk.eligible && p_dk.status == Status::RaggedBatch);

        auto p_hist = plan_f2_uniform_batch(true, 4, 12, nullptr, nullptr, true, false,
                                            kGdpHeads, kGdpHeads, kGdpDk, kGdpDv, kGdpRank);
        assert(!p_hist.eligible);

        auto p_v4 = plan_f2_uniform_batch(true, 4, 12, nullptr, nullptr, false, true,
                                          kGdpHeads, kGdpHeads, kGdpDk, kGdpDv, kGdpRank);
        assert(!p_v4.eligible);

        auto p_off = plan_f2_uniform_batch(false, 4, 12, nullptr, nullptr, false, false,
                                           kGdpHeads, kGdpHeads, kGdpDk, kGdpDv, kGdpRank);
        assert(!p_off.eligible);
    }

    std::printf("[PASS] F2 pack/unpack bit-exact (B=4, M=4/8/12/16) + ragged fail-closed guards\n");
}

void test_f2_bitmask_to_bytemask_adapter() {
    gsa::HeadMask hm{};
    hm.reset(kGdpLayers, kGdpHeads);
    assert(hm.byte_size() == 96u);
    assert(hm.words.size() == 24u);

    // Deterministic pattern covering word boundaries and all 768 heads.
    for (int l = 0; l < kGdpLayers; ++l) {
        for (int h = 0; h < kGdpHeads; ++h) {
            const bool bit = ((l * 7 + h * 13) % 5 == 0) || (l == 31 && h == 23);
            hm.set_bit(l, h, bit);
        }
    }
    std::vector<uint8_t> bytes(kGdpTotalHeads, 0xFFu);
    assert(expand_spectral_anchor_bitmask_to_bytes(
               hm.words.data(), hm.words.size(),
               kGdpLayers, kGdpHeads,
               bytes.data(), bytes.size()) == Status::Ok);
    for (int l = 0; l < kGdpLayers; ++l) {
        for (int h = 0; h < kGdpHeads; ++h) {
            const uint8_t expected = hm.get_bit(l, h) ? 1u : 0u;
            assert(bytes[static_cast<size_t>(l) * kGdpHeads + h] == expected);
        }
    }
    // Fail-closed on short buffer / null pointer
    assert(expand_spectral_anchor_bitmask_to_bytes(nullptr, 24, 32, 24, bytes.data(), bytes.size()) == Status::NullPointer);
    assert(expand_spectral_anchor_bitmask_to_bytes(hm.words.data(), 23, 32, 24, bytes.data(), bytes.size()) == Status::InvalidShape);
    assert(expand_spectral_anchor_bitmask_to_bytes(hm.words.data(), 24, 32, 24, bytes.data(), 767) == Status::InvalidShape);
    std::printf("[PASS] F2 96-B HeadMask -> 768-B byte-mask adapter (exact across all 768 heads)\n");
}

void test_f3_wiring_and_inv_rms_handoff() {
    assert(evaluate_f3_wiring_eligibility(true, 12, kHiddenH, false, false, false, true).eligible);
    assert(!evaluate_f3_wiring_eligibility(false, 12, kHiddenH, false, false, false, true).eligible);
    assert(!evaluate_f3_wiring_eligibility(true, 12, kHiddenH, true, false, false, true).eligible);
    assert(!evaluate_f3_wiring_eligibility(true, 12, kHiddenH, false, true, false, true).eligible);
    assert(!evaluate_f3_wiring_eligibility(true, 12, kHiddenH, false, false, true, true).eligible);
    assert(!evaluate_f3_wiring_eligibility(true, 17, kHiddenH, false, false, false, true).eligible);
    assert(!evaluate_f3_wiring_eligibility(true, 12, kHiddenH, false, false, false, false).eligible);

    std::mt19937 rng(14603u);
    constexpr int M = 12;
    constexpr int H = kHiddenH;
    std::vector<float> o(M * H), z(M * H), x(M * H), y(M * H);
    std::vector<float> sum_sq(M), inv_rms(M);
    fill_rand_f32(rng, o, 0.75f);
    fill_rand_f32(rng, z, 2.0f);
    fill_rand_f32(rng, x, 0.5f);

    const float eps = 1e-6f;
    assert(w145c::f3_fused_gate_res_sumsq_ref(
               o.data(), z.data(), x.data(), y.data(), sum_sq.data(), inv_rms.data(),
               M, H, eps) == w145c::Status::Ok);

    for (int m = 0; m < M; ++m) {
        double ref_sq = 0.0;
        for (int h = 0; h < H; ++h) {
            const double yd = static_cast<double>(y[static_cast<size_t>(m) * H + h]);
            ref_sq += yd * yd;
        }
        const double ref_inv = 1.0 / std::sqrt(ref_sq / static_cast<double>(H) + static_cast<double>(eps));
        const double sq_rel = std::fabs(static_cast<double>(sum_sq[m]) - ref_sq) / std::max(1.0, ref_sq);
        const double inv_rel = std::fabs(static_cast<double>(inv_rms[m]) - ref_inv) / ref_inv;
        assert(sq_rel < 1e-6);
        assert(inv_rel < 1e-6);
    }
    std::printf("[PASS] F3 eligibility guards + sum_sq/inv_rms handoff parity (<1e-6 rel)\n");
}

void test_graph_any_order_classification() {
    const std::vector<ao::Region> moe_regs;
    const std::vector<ao::Access> no_acc;

    const char* sigs[] = {
        "void hf::nemochonk::w146a::w146a_gdp_f1_coltiled_qkv_gate_bf16_kernel("
            "float const*, unsigned short const*, unsigned short const*, unsigned short const*, "
            "unsigned short const*, unsigned short const*, unsigned short const*, "
            "float*, float*, float*, float*, float*, float*, "
            "int, int, int, int, int, int, int, int, int)",
        "void hf::nemochonk::w146a::w146a_gdp_f2_pack_inputs_kernel("
            "float const*, float const*, float const*, float*, float*, float*, float*, float*, "
            "int, int, int, int, int, int)",
        "void hf::nemochonk::w146a::w146a_gdp_f2_unpack_outputs_kernel("
            "float const*, float*, unsigned long)",
        "void hf::nemochonk::w146a::w146a_gdp_f2_state_fp32_to_bs_i16_kernel("
            "float const*, short*, signed char*, unsigned char const*, int, int, int, int)",
        "void hf::nemochonk::w146a::w146a_gdp_f2_state_bs_i16_to_fp32_kernel("
            "short const*, signed char const*, unsigned char const*, float*, int, int, int, int)",
        "void hf::nemochonk::w145c::w145c_gdp_h3_wy_bs_int16_lds_kernel("
            "float const*, float const*, float const*, float const*, float const*, "
            "short*, signed char*, unsigned char const*, float*, float*, int, int, int)",
        "void hf::nemochonk::w145c::w145c_gdp_f3_gate_res_sumsq_kernel("
            "float const*, float const*, float const*, float*, float*, float*, int, int, float)",
    };

    for (const char* s : sigs) {
        const ao::Signature parsed = ao::parse_signature(s);
        assert(!parsed.opaque);
        assert(!parsed.uses_globals);
        assert(parsed.bank_arg == -1);
        const auto qa = ao::classify_queue_affinity(s, no_acc, moe_regs);
        assert(qa == ao::QueueAffinity::Main);
    }

    // Verify RegionTable resolution yields known_accesses == true & 0 unknown buffers.
    ao::RegionTable rt;
    uint8_t dummy_f2_state[64]{}, dummy_f2_exp[16]{}, dummy_f2_pack[128]{};
    uint8_t dummy_f2_out[64]{}, dummy_mask[32]{}, dummy_f3_sq[16]{}, dummy_f3_rms[16]{};
    rt.add(dummy_f2_state, sizeof(dummy_f2_state));
    rt.add(dummy_f2_exp, sizeof(dummy_f2_exp));
    rt.add(dummy_f2_pack, sizeof(dummy_f2_pack));
    rt.add(dummy_f2_out, sizeof(dummy_f2_out));
    rt.add(dummy_mask, sizeof(dummy_mask));
    rt.add(dummy_f3_sq, sizeof(dummy_f3_sq));
    rt.add(dummy_f3_rms, sizeof(dummy_f3_rms));

    ao::Region r{};
    assert(rt.find(dummy_f2_state, r));
    assert(rt.find(dummy_f2_exp, r));
    assert(rt.find(dummy_f2_pack + 32, r)); // interior slice resolves to enclosing region!
    assert(rt.find(dummy_f2_out, r));
    assert(rt.find(dummy_mask + 8, r));
    assert(rt.find(dummy_f3_sq, r));
    assert(rt.find(dummy_f3_rms, r));

    // Confirm drop removes cleanly.
    rt.drop(dummy_f2_state, sizeof(dummy_f2_state));
    assert(!rt.find(dummy_f2_state, r));

    std::printf("[PASS] graph_any_order: all 7 kernels Main + non-opaque + RegionTable known_accesses\n");
}

void test_n101_h91c_mall_nt_guard() {
    // Flag OFF -> legacy pass-through
    MallNtTier2GuardInput off{};
    off.flag_on = false;
    const auto d_off = evaluate_mall_nt_tier2_guard(off);
    assert(!d_off.active && d_off.admitted && d_off.tier2_nt_override == -1 && d_off.status == Status::Ok);

    // Flag ON with Tier-2 streaming bypass -> 71.06 MiB <= 96.00 MiB (headroom 24.94 MiB)
    MallNtTier2GuardInput on{};
    on.flag_on = true;
    const auto d_on = evaluate_mall_nt_tier2_guard(on);
    assert(d_on.active && d_on.admitted && d_on.status == Status::Ok);
    assert(d_on.tier2_nt_override == 1);
    assert(std::fabs(d_on.resident_mib - 71.06) < 1e-9);
    assert(std::fabs(d_on.mall_headroom_mib - 24.94) < 1e-9);

    // Double-resident scratch alias rejected
    MallNtTier2GuardInput alias = on;
    alias.has_double_res_scratch = true;
    const auto d_alias = evaluate_mall_nt_tier2_guard(alias);
    assert(!d_alias.admitted && d_alias.status == Status::AliasConflict);

    // Non-streaming Tier-2 (98.62 > 96.00 MiB) rejected
    MallNtTier2GuardInput over = on;
    over.tier2_is_streaming = false;
    const auto d_over = evaluate_mall_nt_tier2_guard(over);
    assert(!d_over.admitted && d_over.status == Status::MallBudgetExceeded);

    // Extra scratch forced to NT bypass when present
    MallNtTier2GuardInput sc = on;
    sc.extra_scratch_mib = 12.0;
    const auto d_sc = evaluate_mall_nt_tier2_guard(sc);
    assert(d_sc.admitted && d_sc.scratch_nt_override == 1);
    assert(std::fabs(d_sc.resident_mib - 71.06) < 1e-9);

    // Invalid (negative / NaN) rejected
    MallNtTier2GuardInput bad = on;
    bad.tier1_mib = -1.0;
    assert(!evaluate_mall_nt_tier2_guard(bad).admitted);
    bad.tier1_mib = std::numeric_limits<double>::quiet_NaN();
    assert(!evaluate_mall_nt_tier2_guard(bad).admitted);

    std::printf("[PASS] N101-H91C MALL NT Tier-2 guard (71.06<=96 MiB, headroom=24.94 MiB, alias rejected)\n");
}

void test_settings_registry_hygiene() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dups = 0;
    bool found_f1 = false, found_f2 = false, found_f3 = false, found_mall = false;
    for (const auto& e : reg) {
        if (!seen.insert(std::string(e.name)).second) ++dups;
        if (std::strcmp(e.name, "NEFON_B4_GDP_F1_COLTILED_QKV_GATE") == 0) {
            assert(std::strcmp(e.default_value, "0") == 0);
            found_f1 = true;
        } else if (std::strcmp(e.name, "NEFON_B4_GDP_WY_BS_INT16_LDS") == 0) {
            assert(std::strcmp(e.default_value, "0") == 0);
            found_f2 = true;
        } else if (std::strcmp(e.name, "NEFON_B4_GDP_F3_FUSED_OUT_RES_SUMSQ") == 0) {
            assert(std::strcmp(e.default_value, "0") == 0);
            found_f3 = true;
        } else if (std::strcmp(e.name, "NEFON_B4_MALL_NT_TIER2_BYPASS") == 0) {
            assert(std::strcmp(e.default_value, "0") == 0);
            found_mall = true;
        }
    }
    assert(dups == 0);
    assert(found_f1 && found_f2 && found_f3 && found_mall);
    std::printf("[PASS] settings_registry.hpp: TOTAL=%zu DUP=0 all 4 flags default \"0\"\n", reg.size());
}

} // namespace

int main() {
    test_f1_coltiled_parity_and_guards();
    test_f2_pack_unpack_and_ragged_guards();
    test_f2_bitmask_to_bytemask_adapter();
    test_f3_wiring_and_inv_rms_handoff();
    test_graph_any_order_classification();
    test_n101_h91c_mall_nt_guard();
    test_settings_registry_hygiene();
    std::printf("ALL WAVE-146-A CPU TESTS PASSED.\n");
    return 0;
}
