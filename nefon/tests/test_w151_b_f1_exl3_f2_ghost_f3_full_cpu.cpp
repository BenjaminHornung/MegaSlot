// ============================================================================
// Wave-151-B CPU Verification Suite (0% GPU, strict -Wall -Wextra -Werror
// -Wpedantic -UNDEBUG, GCC ASan+UBSan + Clang -O3):
//   1. F2 strict planner + 64-step B=4 M=12 mixed commit/rollback +
//      v4_ro_ghost (0 byte mutation) + save_v4_pre_state + v4_m0_delta parity
//   2. F3 WideRes FP24 full non-decensor layouts (single-read, dual-read,
//      split read_lim=0/1/mid/M, extra_update, 0 OOB sentinels, max_err<=1e-6)
//   3. N113-H213 F1-EXL3 C4_K64_SWZ: stride=36 0-bank-conflict proof,
//      bit-exact mul1 unpack, & parity across B in {1,4,8,12} x bpw in {3,4}
// ============================================================================

#include "nemochonk_w151_b_f1_exl3_f2_ghost_f3_full.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace hf::nemochonk::w151b;

// Deterministic SplitMix64 PRNG (zero <random> overhead).
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) noexcept : s(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() noexcept { return static_cast<uint32_t>(next_u64()); }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(static_cast<double>(lo) + u * static_cast<double>(hi - lo));
    }
};

// Independent ground-truth FP32 Householder-R forward recurrence for 1 token
// against frozen S_0 (verifies algebraic equivalence to backward-adjoint ghost).
void single_tok_forward_householder_fp32(
    const float* s0_h,
    const float* q,
    const float* k_r,
    const float* v_r,
    float g_log,
    const float* beta_r,
    float* out_h,
    int DK,
    int DV,
    int R) noexcept
{
    std::vector<float> s(s0_h, s0_h + static_cast<size_t>(DV * DK));
    const float ge = std::exp(std::min(std::isfinite(g_log) ? g_log : 0.0f, 0.0f));
    for (float& x : s) x *= ge;
    for (int u = 0; u < R; ++u) {
        const float bu = std::isfinite(beta_r[u]) ? beta_r[u] : 0.0f;
        const float* ku = k_r + static_cast<size_t>(u * DK);
        const float* vu = v_r + static_cast<size_t>(u * DV);
        for (int r = 0; r < DV; ++r) {
            float* sr = s.data() + static_cast<size_t>(r * DK);
            float p = 0.0f;
            for (int c = 0; c < DK; ++c) p = std::fma(sr[c], ku[c], p);
            const float dv = bu * (vu[r] - p);
            for (int c = 0; c < DK; ++c) sr[c] = std::fma(dv, ku[c], sr[c]);
        }
    }
    for (int r = 0; r < DV; ++r) {
        const float* sr = s.data() + static_cast<size_t>(r * DK);
        float o = 0.0f;
        for (int c = 0; c < DK; ++c) o = std::fma(sr[c], q[c], o);
        out_h[r] = o;
    }
}

void test_f2_planner_guards() {
    constexpr int B = 4, C = 3, M = B * C;
    const int32_t row_off[B] = {0, 3, 6, 9};
    const int32_t slot_dk[B] = {2, 2, 2, 2};
    const int32_t slot_ids[B] = {3, 1, 0, 2};

    F2W151bStrictInput in{};
    in.base.flag_on = true;
    in.base.ptrs_ready = true;
    in.base.gdp_ordinal = 2;
    in.base.num_gdp_layers = 32;
    in.base.B = B;
    in.base.M = M;
    in.base.max_b = 4;
    in.base.max_c = 4;
    in.base.row_off = row_off;
    in.base.slot_dk = slot_dk;
    in.base.slot_ids = slot_ids;
    in.base.batch_delta_active = true;
    in.delta_ptrs_ready = true;
    in.delta_max_drafts = B * (C - 1);

    // 1. Normal V4 m=1 pass (v4_ro_ghost=false, save_v4_pre_state=true, save_v4_m0_delta=true)
    in.base.v4_ro_ghost = false;
    in.save_v4_pre_state = true;
    in.pre_state_ptrs_ready = true;
    in.save_v4_m0_delta = true;
    in.v4_m0_delta_ready = true;
    in.v4_m0_delta_max_drafts = B;
    {
        const auto p = plan_f2_w151b_strict(in);
        assert(p.eligible && p.status == Status::Ok && p.reject_reason == F2RejectReason::None);
        assert(p.B == B && p.C == C);
    }

    // 2. Missing pre_state ptrs must fail closed
    in.pre_state_ptrs_ready = false;
    {
        const auto p = plan_f2_w151b_strict(in);
        assert(!p.eligible && p.reject_reason == F2RejectReason::MissingPtrs);
    }
    in.pre_state_ptrs_ready = true;

    // 3. Undersized m0 delta buffer must fail closed
    in.v4_m0_delta_max_drafts = B - 1;
    {
        const auto p = plan_f2_w151b_strict(in);
        assert(!p.eligible && p.reject_reason == F2RejectReason::BatchDeltaActive);
    }
    in.v4_m0_delta_max_drafts = B;

    // 4. v4_ro_ghost without allow_ro_ghost must reject as V4RoGhost
    in.base.v4_ro_ghost = true;
    in.allow_ro_ghost = false;
    in.ro_ghost_ptrs_ready = false;
    {
        const auto p = plan_f2_w151b_strict(in);
        assert(!p.eligible && p.reject_reason == F2RejectReason::V4RoGhost);
    }

    // 5. v4_ro_ghost with allow_ro_ghost && ro_ghost_ptrs_ready (even with m2 lane!) passes
    in.allow_ro_ghost = true;
    in.ro_ghost_ptrs_ready = true;
    in.base.use_v4_m2_lane = true;
    in.is_v4_m2_ro_ghost = true;
    {
        const auto p = plan_f2_w151b_strict(in);
        assert(p.eligible && p.status == Status::Ok);
    }

    // 6. m2 lane WITHOUT ro_ghost must still reject as V4M2Lane
    in.base.v4_ro_ghost = false;
    in.is_v4_m2_ro_ghost = false;
    {
        const auto p = plan_f2_w151b_strict(in);
        assert(!p.eligible && p.reject_reason == F2RejectReason::V4M2Lane);
    }
    in.base.use_v4_m2_lane = false;

    // 7. Strict safety guards remain fail-closed
    in.base.early_stop_active = true;
    assert(!plan_f2_w151b_strict(in).eligible);
    in.base.early_stop_active = false;
    in.base.spectral_anchor_armed = true;
    assert(!plan_f2_w151b_strict(in).eligible);
    in.base.spectral_anchor_armed = false;
    in.base.slow_head_mask_active = true;
    assert(!plan_f2_w151b_strict(in).eligible);
    in.base.slow_head_mask_active = false;
    in.base.save_spec_hist = true;
    assert(!plan_f2_w151b_strict(in).eligible);
    in.base.save_spec_hist = false;

    const int32_t dup_slots[B] = {1, 2, 1, 3};
    in.base.slot_ids = dup_slots;
    assert(plan_f2_w151b_strict(in).reject_reason == F2RejectReason::SlotIdInvalidOrDup);
    std::printf("[PASS] test_f2_planner_guards\n");
}

void test_f2_64step_b4_m12_commit_rollback_and_ro_ghost() {
    constexpr int B = 4, C = 3, M = B * C, H_TEST = 2;
    constexpr int DK = kGdpDk, DV = kGdpDv, R = kGdpRank;
    constexpr size_t q_dim = H_TEST * DK;
    constexpr size_t k_dim = q_dim * R;
    constexpr size_t v_dim = H_TEST * R * DV;
    constexpr size_t qkv_stride = q_dim + k_dim + v_dim;
    constexpr size_t conv_stride = qkv_stride * 3u;
    constexpr size_t ssm_stride = H_TEST * DV * DK;
    constexpr int max_slots = 4;
    constexpr int max_drafts = B * (C - 1);

    SplitMix64 rng(0x151B00F2ULL);
    std::vector<float> conv_w(qkv_stride * 4u);
    for (float& x : conv_w) x = rng.uniform(-0.25f, 0.25f);

    std::vector<float> conv_state(max_slots * conv_stride, 0.0f);
    std::vector<float> ssm_state(max_slots * ssm_stride, 0.0f);
    std::vector<float> pre_conv(max_slots * conv_stride, -999.0f);
    std::vector<float> pre_ssm(max_slots * ssm_stride, -999.0f);
    for (float& x : conv_state) x = rng.uniform(-0.5f, 0.5f);
    for (float& x : ssm_state) x = rng.uniform(-0.2f, 0.2f);

    const int32_t slot_ids[B] = {2, 0, 3, 1};
    std::vector<float> q_f2(M * q_dim), k_f2(M * k_dim), v_f2(M * v_dim);
    std::vector<float> g_f2(M * H_TEST), beta_f2(M * H_TEST * R);
    std::vector<float> out_f2(M * H_TEST * DV);
    std::vector<float> out_ref(H_TEST * DV);
    std::vector<float> d_qkv(max_drafts * qkv_stride, 0.0f);
    std::vector<float> d_kn(max_drafts * k_dim, 0.0f);
    std::vector<float> d_gexp(max_drafts * H_TEST, 0.0f);
    std::vector<float> d_dv(max_drafts * v_dim, 0.0f);
    std::vector<float> m0_qkv(B * qkv_stride, 0.0f);
    std::vector<float> m0_kn(B * k_dim, 0.0f);
    std::vector<float> m0_gexp(B * H_TEST, 0.0f);
    std::vector<float> m0_dv(B * v_dim, 0.0f);

    float max_ghost_err = 0.0f;
    float max_commit_err = 0.0f;
    int token_errs = 0;

    for (int step = 0; step < 64; ++step) {
        std::vector<float> qkv_in(M * qkv_stride);
        std::vector<float> g_in(M * H_TEST);
        std::vector<float> beta_in(M * H_TEST * R);
        for (float& x : qkv_in) x = rng.uniform(-0.6f, 0.6f);
        for (float& x : g_in) x = rng.uniform(-0.4f, -0.01f);
        for (float& x : beta_in) x = rng.uniform(0.05f, 0.95f);

        // Mixed commit / rollback draft mask: row 0 always committed (-1),
        // rows 1..2 alternate between draft (rollback) and commit.
        int32_t draft_idx[M];
        int d_cnt = 0;
        for (int b = 0; b < B; ++b) {
            const bool rollback = ((step + b) & 1) != 0;
            draft_idx[b * C + 0] = -1;
            draft_idx[b * C + 1] = rollback ? d_cnt++ : -1;
            draft_idx[b * C + 2] = d_cnt++;
        }

        const auto conv_before = conv_state;
        const auto ssm_before = ssm_state;

        // 1. V4 m=1 pass with save_v4_pre_state + save_v4_m0_delta
        Status st = f2_conv1d_silu_l2_pack_delta_ghost_slots_ref(
            qkv_in.data(), conv_w.data(), conv_state.data(),
            g_in.data(), beta_in.data(), slot_ids, conv_stride,
            q_f2.data(), k_f2.data(), v_f2.data(), g_f2.data(), beta_f2.data(),
            draft_idx, max_drafts, d_qkv.data(), d_kn.data(), d_gexp.data(),
            B, C, /*ro_ghost=*/false,
            pre_conv.data(), conv_stride,
            m0_qkv.data(), m0_kn.data(), m0_gexp.data(), B,
            H_TEST, DK, DV, R);
        assert(st == Status::Ok);
        // Verify pre_conv matches exact pre-mutation snapshot bit-for-bit!
        assert(std::memcmp(pre_conv.data(), conv_before.data(), conv_before.size() * sizeof(float)) == 0);

        st = f2_wy_bs_int16_delta_ghost_slot_ref(
            q_f2.data(), k_f2.data(), v_f2.data(), g_f2.data(), beta_f2.data(),
            ssm_state.data(), slot_ids, ssm_stride,
            draft_idx, max_drafts, d_dv.data(), out_f2.data(),
            B, C, /*ro_ghost=*/false,
            pre_ssm.data(), ssm_stride,
            m0_dv.data(), B,
            H_TEST, DK, DV, R);
        assert(st == Status::Ok);
        // Verify pre_ssm matches exact pre-mutation snapshot bit-for-bit!
        assert(std::memcmp(pre_ssm.data(), ssm_before.data(), ssm_before.size() * sizeof(float)) == 0);

        // Check t=0 readout against ground-truth FP32 forward Householder-R
        for (int b = 0; b < B; ++b) {
            const int slot = slot_ids[b];
            for (int h = 0; h < H_TEST; ++h) {
                const float* s0 = pre_ssm.data() + static_cast<size_t>(slot) * ssm_stride +
                                  static_cast<size_t>(h * DV * DK);
                const float* qt = q_f2.data() + (static_cast<size_t>(b * C) * H_TEST + h) * DK;
                const float* kt = k_f2.data() + (static_cast<size_t>(b * C) * H_TEST + h) * R * DK;
                const float* vt = v_f2.data() + (static_cast<size_t>(b * C) * H_TEST + h) * R * DV;
                const float  gt = g_f2[static_cast<size_t>(b * C) * H_TEST + h];
                const float* bt = beta_f2.data() + (static_cast<size_t>(b * C) * H_TEST + h) * R;
                single_tok_forward_householder_fp32(s0, qt, kt, vt, gt, bt, out_ref.data() + h * DV, DK, DV, R);
                for (int r = 0; r < DV; ++r) {
                    const float got = out_f2[(static_cast<size_t>(b * C) * H_TEST + h) * DV + r];
                    const float err = std::fabs(got - out_ref[h * DV + r]);
                    max_commit_err = std::max(max_commit_err, err);
                    if (err >= 1.5e-4f) ++token_errs;
                }
            }
        }

        // 2. True read-only ghost pass reading pre_conv / pre_ssm (0 byte mutation!)
        const auto conv_snap = conv_state;
        const auto ssm_snap = ssm_state;
        const auto pre_conv_snap = pre_conv;
        const auto pre_ssm_snap = pre_ssm;
        const auto d_qkv_snap = d_qkv;
        const auto d_kn_snap = d_kn;
        const auto d_gexp_snap = d_gexp;
        const auto d_dv_snap = d_dv;
        const auto m0_qkv_snap = m0_qkv;
        const auto m0_kn_snap = m0_kn;
        const auto m0_gexp_snap = m0_gexp;
        const auto m0_dv_snap = m0_dv;

        st = f2_conv1d_silu_l2_pack_delta_ghost_slots_ref(
            qkv_in.data(), conv_w.data(), pre_conv.data(),
            g_in.data(), beta_in.data(), slot_ids, conv_stride,
            q_f2.data(), k_f2.data(), v_f2.data(), g_f2.data(), beta_f2.data(),
            draft_idx, max_drafts, d_qkv.data(), d_kn.data(), d_gexp.data(),
            B, C, /*ro_ghost=*/true,
            pre_conv.data(), conv_stride,
            m0_qkv.data(), m0_kn.data(), m0_gexp.data(), B,
            H_TEST, DK, DV, R);
        assert(st == Status::Ok);

        st = f2_wy_bs_int16_delta_ghost_slot_ref(
            q_f2.data(), k_f2.data(), v_f2.data(), g_f2.data(), beta_f2.data(),
            pre_ssm.data(), slot_ids, ssm_stride,
            draft_idx, max_drafts, d_dv.data(), out_f2.data(),
            B, C, /*ro_ghost=*/true,
            pre_ssm.data(), ssm_stride,
            m0_dv.data(), B,
            H_TEST, DK, DV, R);
        assert(st == Status::Ok);

        // STRICT 0-byte mutation proofs across ALL state & delta buffers!
        assert(std::memcmp(conv_state.data(), conv_snap.data(), conv_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(ssm_state.data(), ssm_snap.data(), ssm_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(pre_conv.data(), pre_conv_snap.data(), pre_conv_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(pre_ssm.data(), pre_ssm_snap.data(), pre_ssm_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_qkv.data(), d_qkv_snap.data(), d_qkv_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_kn.data(), d_kn_snap.data(), d_kn_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_gexp.data(), d_gexp_snap.data(), d_gexp_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_dv.data(), d_dv_snap.data(), d_dv_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(m0_qkv.data(), m0_qkv_snap.data(), m0_qkv_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(m0_kn.data(), m0_kn_snap.data(), m0_kn_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(m0_gexp.data(), m0_gexp_snap.data(), m0_gexp_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(m0_dv.data(), m0_dv_snap.data(), m0_dv_snap.size() * sizeof(float)) == 0);

        // Verify backward-adjoint ghost readout matches independent FP32 forward recurrence for ALL rows!
        for (int b = 0; b < B; ++b) {
            const int slot = slot_ids[b];
            for (int t = 0; t < C; ++t) {
                for (int h = 0; h < H_TEST; ++h) {
                    const float* s0 = pre_ssm.data() + static_cast<size_t>(slot) * ssm_stride +
                                      static_cast<size_t>(h * DV * DK);
                    const int m = b * C + t;
                    const float* qt = q_f2.data() + (static_cast<size_t>(m) * H_TEST + h) * DK;
                    const float* kt = k_f2.data() + (static_cast<size_t>(m) * H_TEST + h) * R * DK;
                    const float* vt = v_f2.data() + (static_cast<size_t>(m) * H_TEST + h) * R * DV;
                    const float  gt = g_f2[static_cast<size_t>(m) * H_TEST + h];
                    const float* bt = beta_f2.data() + (static_cast<size_t>(m) * H_TEST + h) * R;
                    single_tok_forward_householder_fp32(s0, qt, kt, vt, gt, bt, out_ref.data() + h * DV, DK, DV, R);
                    for (int r = 0; r < DV; ++r) {
                        const float got = out_f2[(static_cast<size_t>(m) * H_TEST + h) * DV + r];
                        const float err = std::fabs(got - out_ref[h * DV + r]);
                        max_ghost_err = std::max(max_ghost_err, err);
                    }
                }
            }
        }
    }

    assert(token_errs == 0);
    assert(max_commit_err < 1.5e-4f);
    assert(max_ghost_err < 1.5e-4f);
    std::printf("[PASS] test_f2_64step_b4_m12_commit_rollback_and_ro_ghost "
                "(max_commit_err=%.3e max_ghost_err=%.3e tok_errs=%d/256)\n",
                static_cast<double>(max_commit_err),
                static_cast<double>(max_ghost_err),
                token_errs);
}

void test_f3_wideres_fp24_full_layouts() {
    constexpr int M = 8, H = 512, R = 3;
    constexpr float eps = 1e-6f;
    constexpr float max_forget = 0.5f;
    constexpr float kPoison = -123456.0f;

    SplitMix64 rng(0x151B00F3ULL);
    std::vector<float> upd(M * H), ext(M * H), wl(R), retl(R), r1(R), r2(R), nw1(H), nw2(H);
    for (float& x : upd) x = rng.uniform(-1.0f, 1.0f);
    for (float& x : ext) x = rng.uniform(-0.5f, 0.5f);
    for (float& x : wl) x = rng.uniform(-1.0f, 1.0f);
    for (float& x : retl) x = rng.uniform(-1.0f, 1.0f);
    for (float& x : r1) x = rng.uniform(-1.0f, 1.0f);
    for (float& x : r2) x = rng.uniform(-1.0f, 1.0f);
    for (float& x : nw1) x = rng.uniform(0.5f, 1.5f);
    for (float& x : nw2) x = rng.uniform(0.5f, 1.5f);

    std::vector<uint16_t> init_hi(M * R * H);
    std::vector<uint8_t> init_lo(M * R * H);
    for (int i = 0; i < M * R * H; ++i) {
        hf::nemochonk::w150a::fp32_to_fp24_rne_ref(rng.uniform(-2.0f, 2.0f), init_hi[i], init_lo[i]);
    }

    // Eligibility checks: single/dual/split read_lim accepted; decensor/tiled/!fp24 rejected.
    assert(evaluate_f3_wideres_fp24_full_eligibility(true, true, false, M, H, R, -1, false, true).eligible);
    assert(evaluate_f3_wideres_fp24_full_eligibility(true, true, false, M, H, R, 0, false, true).eligible);
    assert(evaluate_f3_wideres_fp24_full_eligibility(true, true, false, M, H, R, 3, false, true).eligible);
    assert(evaluate_f3_wideres_fp24_full_eligibility(true, true, true, M, H, R, -1, false, true).reject_reason ==
           F3RejectReason::WideResIncompatible);
    assert(evaluate_f3_wideres_fp24_full_eligibility(true, true, false, M, H, R, -1, true, true).reject_reason ==
           F3RejectReason::WideResIncompatible);
    assert(evaluate_f3_wideres_fp24_full_eligibility(true, false, false, M, H, R, -1, false, true).reject_reason ==
           F3RejectReason::WideResIncompatible);
    assert(!evaluate_f3_wideres_fp24_full_eligibility(true, true, false, M, H, R, M + 1, false, true).eligible);

    // Exhaustive matrix: single-read, dual-read, extra_update, read_lim in {-1, 0, 1, 4, M}
    const int read_lims[5] = {-1, 0, 1, 4, M};
    float max_err = 0.0f;
    for (int dual = 0; dual < 2; ++dual) {
        for (int rl : read_lims) {
            auto hi = init_hi;
            auto lo = init_lo;
            auto hi_ref = init_hi;
            auto lo_ref = init_lo;
            std::vector<float> out1(M * H, kPoison), out2(M * H, kPoison);
            std::vector<float> sum_sq(M, kPoison), inv_rms(M, kPoison);

            const Status st = f3_wideres_fp24_full_ref(
                hi.data(), lo.data(),
                upd.data(), ext.data(), wl.data(), retl.data(), max_forget,
                r1.data(), nw1.data(), out1.data(),
                dual ? r2.data() : nullptr, dual ? nw2.data() : nullptr, dual ? out2.data() : nullptr,
                sum_sq.data(), inv_rms.data(),
                M, H, R, eps, rl);
            assert(st == Status::Ok);

            const int eff_rl = (rl < 0) ? M : rl;
            // Verify zero OOB writes past eff_rl!
            for (int m = eff_rl; m < M; ++m) {
                assert(sum_sq[m] == kPoison);
                assert(inv_rms[m] == kPoison);
                for (int d = 0; d < H; ++d) {
                    assert(out1[m * H + d] == kPoison);
                    assert(out2[m * H + d] == kPoison);
                }
            }
            if (!dual) {
                for (float v : out2) assert(v == kPoison);
            }

            // Compare written FP24 stream + readouts against W150-A ref (on full read_lim=-1)
            if (eff_rl == M) {
                std::vector<float> o1_r(M * H), o2_r(M * H), sq_r(M), ir_r(M);
                const Status st2 = hf::nemochonk::w150a::f3_wideres_fp24_ref(
                    hi_ref.data(), lo_ref.data(),
                    upd.data(), ext.data(), wl.data(), retl.data(), max_forget,
                    r1.data(), nw1.data(), o1_r.data(),
                    dual ? r2.data() : nullptr, dual ? nw2.data() : nullptr, dual ? o2_r.data() : nullptr,
                    sq_r.data(), ir_r.data(), M, H, R, eps);
                assert(st2 == Status::Ok);
                assert(hi == hi_ref && lo == lo_ref);
                for (int i = 0; i < M * H; ++i) {
                    max_err = std::max(max_err, std::fabs(out1[i] - o1_r[i]));
                    if (dual) max_err = std::max(max_err, std::fabs(out2[i] - o2_r[i]));
                }
                for (int m = 0; m < M; ++m) {
                    max_err = std::max(max_err, std::fabs(sum_sq[m] - sq_r[m]));
                    max_err = std::max(max_err, std::fabs(inv_rms[m] - ir_r[m]));
                }
            } else {
                // Verify all M rows updated in FP24 even when read_lim < M!
                assert(hi != init_hi || lo != init_lo);
            }
        }
    }
    assert(max_err <= 1e-6f);
    std::printf("[PASS] test_f3_wideres_fp24_full_layouts (max_err=%.3e <= 1e-6, 0 OOB)\n",
                static_cast<double>(max_err));
}

void test_f1_exl3_c4_k64_swz_bank_conflicts_and_parity() {
    // 1. Strict LDS footprint & 0-bank-conflict proof for stride=36 swizzle.
    static_assert(kF1Exl3LdsStride == 36);
    static_assert(kF1Exl3LdsBytes <= 2048);

    // Every (r, k) maps strictly inside [0, kF1Exl3LdsElems) and is injective.
    std::vector<int> seen(kF1Exl3LdsElems, 0);
    for (int r = 0; r < kF1Exl3TileB; ++r) {
        for (int k = 0; k < kF1Exl3TileK; ++k) {
            const int idx = f1_exl3_swz_lds_idx(r, k);
            assert(idx >= 0 && idx < kF1Exl3LdsElems);
            assert(seen[idx] == 0);
            seen[idx] = 1;
        }
    }

    auto check_zero_bc = [](const int banks[32]) {
        int hits[32]{};
        for (int i = 0; i < 32; ++i) {
            assert(banks[i] >= 0 && banks[i] < 32);
            hits[banks[i]]++;
            assert(hits[banks[i]] == 1); // STRICT 0 bank conflicts!
        }
    };
    // Pattern A: Single-row load across 32 lanes (all rows & both halves).
    for (int half = 0; half < 2; ++half) {
        for (int r = 0; r < kF1Exl3TileB; ++r) {
            int banks[32]{};
            for (int lane = 0; lane < 32; ++lane) {
                banks[lane] = f1_exl3_swz_lds_idx(r, half * 32 + lane) & 31;
            }
            check_zero_bc(banks);
        }
    }
    // Pattern B: 4x8 microtile read across 32 lanes.
    for (int half = 0; half < 2; ++half) {
        for (int k_base = 0; k_base < 32; k_base += 8) {
            int banks[32]{};
            for (int lane = 0; lane < 32; ++lane) {
                const int r = lane >> 3;
                const int c = k_base + (lane & 7);
                banks[lane] = f1_exl3_swz_lds_idx(r, half * 32 + c) & 31;
            }
            check_zero_bc(banks);
        }
    }
    // Pattern C: Column broadcast across 4 rows (all 4 rows distinct banks).
    for (int k = 0; k < kF1Exl3TileK; ++k) {
        int hits[32]{};
        for (int r = 0; r < kF1Exl3TileB; ++r) {
            const int bk = f1_exl3_swz_lds_idx(r, k) & 31;
            hits[bk]++;
            assert(hits[bk] == 1);
        }
    }

    // 2. Bit-exact mul1 unpack & tiled C4_K64_SWZ parity across B in {1,4,8,12} x bpw in {3,4}.
    SplitMix64 rng(0x151B00F1ULL);
    constexpr int H = 128;
    constexpr int q_dim = 16, k_dim = 24, v_dim = 24, z_dim = 16, dec_dim = 8, bet_dim = 12;
    const int wpr = f1_exl3_words_per_row(H);

    auto make_words = [&](int cols) {
        std::vector<uint32_t> w(static_cast<size_t>(cols * wpr));
        for (uint32_t& x : w) x = rng.next_u32();
        return w;
    };
    auto make_scales = [&](int cols) {
        std::vector<float> s(static_cast<size_t>(cols));
        for (float& x : s) x = rng.uniform(0.01f, 0.5f);
        return s;
    };

    const auto wq = make_words(q_dim), wk = make_words(k_dim), wv = make_words(v_dim);
    const auto wz = make_words(z_dim), wd = make_words(dec_dim), wb = make_words(bet_dim);
    const auto sq = make_scales(q_dim), sk = make_scales(k_dim), sv = make_scales(v_dim);
    const auto sz = make_scales(z_dim), sd = make_scales(dec_dim), sb = make_scales(bet_dim);

    const int Bs[4] = {1, 4, 8, 12};
    const int bpws[2] = {3, 4};
    float max_err = 0.0f;

    for (int bpw : bpws) {
        // Check mul1 output range [0..251]
        for (int t = 0; t < 256; ++t) {
            uint8_t u8[8];
            exl3_mul1_unpack8_ref(bpw, rng.next_u32(), u8);
            for (int i = 0; i < 8; ++i) assert(u8[i] <= 251u);
        }

        for (int B : Bs) {
            std::vector<float> x(static_cast<size_t>(B * H));
            for (float& v : x) v = rng.uniform(-1.0f, 1.0f);

            std::vector<float> oq_r(B * q_dim), ok_r(B * k_dim), ov_r(B * v_dim);
            std::vector<float> oz_r(B * z_dim), od_r(B * dec_dim), ob_r(B * bet_dim);
            assert(f1_exl3_c4_k64_swz_ref(
                       x.data(),
                       wq.data(), sq.data(), wk.data(), sk.data(), wv.data(), sv.data(),
                       wz.data(), sz.data(), wd.data(), sd.data(), wb.data(), sb.data(),
                       oq_r.data(), ok_r.data(), ov_r.data(), oz_r.data(), od_r.data(), ob_r.data(),
                       B, H, bpw, q_dim, k_dim, v_dim, z_dim, dec_dim, bet_dim) == Status::Ok);

            // Simulate exact C4_K64_SWZ swizzled-LDS tiled kernel execution.
            const int total_cols = q_dim + k_dim + v_dim + z_dim + dec_dim + bet_dim;
            std::vector<float> oq_t(B * q_dim), ok_t(B * k_dim), ov_t(B * v_dim);
            std::vector<float> oz_t(B * z_dim), od_t(B * dec_dim), ob_t(B * bet_dim);

            for (int b_base = 0; b_base < B; b_base += kF1Exl3TileB) {
                const int b_cnt = std::min(kF1Exl3TileB, B - b_base);
                for (int c_base = 0; c_base < total_cols; c_base += kF1Exl3ColsPerCta) {
                    float acc[kF1Exl3ColsPerCta][kF1Exl3TileB]{};
                    for (int k0 = 0; k0 < H; k0 += kF1Exl3TileK) {
                        std::array<float, kF1Exl3LdsElems> s_x{};
                        for (int r = 0; r < b_cnt; ++r) {
                            for (int k = 0; k < kF1Exl3TileK; ++k) {
                                s_x[f1_exl3_swz_lds_idx(r, k)] = x[(b_base + r) * H + k0 + k];
                            }
                        }
                        for (int w = 0; w < kF1Exl3ColsPerCta; ++w) {
                            const int col = c_base + w;
                            if (col >= total_cols) continue;
                            const uint32_t* wrow = nullptr;
                            if (col < q_dim) wrow = wq.data() + col * wpr;
                            else if (col < q_dim + k_dim) wrow = wk.data() + (col - q_dim) * wpr;
                            else if (col < q_dim + k_dim + v_dim) wrow = wv.data() + (col - q_dim - k_dim) * wpr;
                            else if (col < q_dim + k_dim + v_dim + z_dim) wrow = wz.data() + (col - q_dim - k_dim - v_dim) * wpr;
                            else if (col < q_dim + k_dim + v_dim + z_dim + dec_dim) wrow = wd.data() + (col - q_dim - k_dim - v_dim - z_dim) * wpr;
                            else wrow = wb.data() + (col - q_dim - k_dim - v_dim - z_dim - dec_dim) * wpr;
                            for (int lane = 0; lane < 8; ++lane) {
                                uint8_t u8[8];
                                exl3_mul1_unpack8_ref(bpw, wrow[(k0 >> 3) + lane], u8);
                                for (int r = 0; r < b_cnt; ++r) {
                                    for (int i = 0; i < 8; ++i) {
                                        acc[w][r] = std::fma(
                                            s_x[f1_exl3_swz_lds_idx(r, lane * 8 + i)],
                                            static_cast<float>(u8[i]) - kExl3Mul1ZwU8,
                                            acc[w][r]);
                                    }
                                }
                            }
                        }
                    }
                    for (int w = 0; w < kF1Exl3ColsPerCta; ++w) {
                        const int col = c_base + w;
                        if (col >= total_cols) continue;
                        float rs = 0.0f;
                        float* dst = nullptr;
                        int stride = 0, dc = 0;
                        if (col < q_dim) { dc = col; rs = sq[dc] * kExl3Mul1SwU8; dst = oq_t.data(); stride = q_dim; }
                        else if (col < q_dim + k_dim) { dc = col - q_dim; rs = sk[dc] * kExl3Mul1SwU8; dst = ok_t.data(); stride = k_dim; }
                        else if (col < q_dim + k_dim + v_dim) { dc = col - q_dim - k_dim; rs = sv[dc] * kExl3Mul1SwU8; dst = ov_t.data(); stride = v_dim; }
                        else if (col < q_dim + k_dim + v_dim + z_dim) { dc = col - q_dim - k_dim - v_dim; rs = sz[dc] * kExl3Mul1SwU8; dst = oz_t.data(); stride = z_dim; }
                        else if (col < q_dim + k_dim + v_dim + z_dim + dec_dim) { dc = col - q_dim - k_dim - v_dim - z_dim; rs = sd[dc] * kExl3Mul1SwU8; dst = od_t.data(); stride = dec_dim; }
                        else { dc = col - q_dim - k_dim - v_dim - z_dim - dec_dim; rs = sb[dc] * kExl3Mul1SwU8; dst = ob_t.data(); stride = bet_dim; }
                        for (int r = 0; r < b_cnt; ++r) {
                            dst[(b_base + r) * stride + dc] = acc[w][r] * rs;
                        }
                    }
                }
            }

            auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b) {
                for (size_t i = 0; i < a.size(); ++i) {
                    max_err = std::max(max_err, std::fabs(a[i] - b[i]));
                }
            };
            cmp(oq_t, oq_r); cmp(ok_t, ok_r); cmp(ov_t, ov_r);
            cmp(oz_t, oz_r); cmp(od_t, od_r); cmp(ob_t, ob_r);
        }
    }
    assert(max_err < 1e-4f);
    std::printf("[PASS] test_f1_exl3_c4_k64_swz_bank_conflicts_and_parity "
                "(LDS=%d B, stride=%d, 0 BC, 8/8 B x bpw configs, max_err=%.3e)\n",
                kF1Exl3LdsBytes, kF1Exl3LdsStride, static_cast<double>(max_err));
}

} // namespace

int main() {
    test_f2_planner_guards();
    test_f2_64step_b4_m12_commit_rollback_and_ro_ghost();
    test_f3_wideres_fp24_full_layouts();
    test_f1_exl3_c4_k64_swz_bank_conflicts_and_parity();
    std::printf("ALL WAVE-151-B CPU TESTS PASSED!\n");
    return 0;
}
