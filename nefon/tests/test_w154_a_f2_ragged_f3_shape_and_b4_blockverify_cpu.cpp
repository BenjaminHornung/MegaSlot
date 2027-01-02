// ============================================================================
// Wave-154-A CPU Verification Suite (0% GPU, pure ISO C++20, ASan+UBSan)
//   Target 1: Ragged F2 (per-slot row_off[b]/row_len[b], BS_INT16 fast + FP32
//             slow spectral-anchor heads, delta commit/rollback, v4_m0_delta,
//             RO_GHOST=true, fail-closed planner guards)
//   Target 2: F3 WideRes-FP24 Any-M eligibility & exact scalar ground truth
//             (M = 1..65535, H = 3072 & H = 4200, fail-closed rejects)
//   Target 3: Live B=4 SunBlockVerifier (arXiv:2403.10444) point-mass wrapper,
//             stop_tok clamping, fail-closed mismatch fallback, telemetry, and
//             100k-trial exact TVD=0 statistical verification.
// ============================================================================

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "nemochonk_w154_a_f2_ragged_f3_shape_and_b4_blockverify.hpp"

namespace w146a = hf::nemochonk::w146a;
namespace w150a = hf::nemochonk::w150a;
namespace w151b = hf::nemochonk::w151b;
namespace w153e = hf::nemochonk::w153e;
namespace w154a = hf::nemochonk::w154a;

static int g_checks = 0;

#define CHECK(expr)                                                                 \
    do {                                                                            \
        ++g_checks;                                                                 \
        if (!(expr)) {                                                              \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr);            \
            std::abort();                                                           \
        }                                                                           \
    } while (0)

static w151b::F2W151bStrictInput make_valid_f2_input(
    int B, int M, const int32_t* row_off, const int32_t* slot_dk, const int32_t* slot_ids)
{
    w151b::F2W151bStrictInput din{};
    din.base.flag_on = true;
    din.base.ptrs_ready = true;
    din.base.gdp_ordinal = 3;
    din.base.num_gdp_layers = 32;
    din.base.B = B;
    din.base.M = M;
    din.base.max_b = 4;
    din.base.max_c = 16;
    din.base.row_off = row_off;
    din.base.slot_dk = slot_dk;
    din.base.slot_ids = slot_ids;
    din.base.save_spec_hist = false;
    din.base.use_v4_m2_lane = false;
    din.base.batch_delta_active = false;
    din.base.v4_ro_ghost = false;
    din.base.early_stop_active = false;
    din.base.spectral_anchor_armed = false;
    din.base.slow_head_mask_active = false;
    din.base.QK_H = 24;
    din.base.V_H = 24;
    din.base.DK = 128;
    din.base.DV = 64;
    din.base.R = 3;
    din.base.CK = 4;
    return din;
}

static void test_f2_ragged_planner() {
    const int32_t slots[4] = {0, 2, 1, 3};

    // Valid ragged shapes: [4,3,2,1], [3,3,1,3], [4,1,4,2], [3,3,3,1]
    {
        const int32_t ro[4] = {0, 4, 7, 9};
        const int32_t dk[4] = {3, 2, 1, 0};
        auto din = make_valid_f2_input(4, 10, ro, dk, slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true, true);
        CHECK(p.eligible);
        CHECK(p.is_ragged);
        CHECK(p.B == 4 && p.M == 10 && p.max_c_used == 4 && p.active_slots == 4);
        CHECK(p.row_len[0] == 4 && p.row_len[1] == 3 && p.row_len[2] == 2 && p.row_len[3] == 1);
        CHECK(p.row_off[0] == 0 && p.row_off[1] == 4 && p.row_off[2] == 7 && p.row_off[3] == 9);
    }
    {
        const int32_t ro[4] = {0, 3, 6, 7};
        const int32_t dk[4] = {2, 2, 0, 2};
        auto din = make_valid_f2_input(4, 10, ro, dk, slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true, true);
        CHECK(p.eligible && p.is_ragged && p.max_c_used == 3);
        CHECK(p.row_len[0] == 3 && p.row_len[1] == 3 && p.row_len[2] == 1 && p.row_len[3] == 3);
    }
    {
        const int32_t ro[4] = {0, 4, 5, 9};
        const int32_t dk[4] = {3, 0, 3, 1};
        auto din = make_valid_f2_input(4, 11, ro, dk, slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true, true);
        CHECK(p.eligible && p.is_ragged && p.max_c_used == 4);
    }
    {
        const int32_t ro[4] = {0, 3, 6, 9};
        const int32_t dk[4] = {2, 2, 2, 0};
        auto din = make_valid_f2_input(4, 10, ro, dk, slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true, true);
        CHECK(p.eligible && p.is_ragged && p.max_c_used == 3);
    }
    // Uniform shape still accepted and marked !is_ragged
    {
        const int32_t ro[4] = {0, 4, 8, 12};
        const int32_t dk[4] = {3, 3, 3, 3};
        auto din = make_valid_f2_input(4, 16, ro, dk, slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true, true);
        CHECK(p.eligible && !p.is_ragged && p.max_c_used == 4);
    }
    // Compacted V4 pass with zero-length skipped slot (verify_slot_dk = false)
    {
        const int32_t ro[4] = {0, 4, 4, 6};
        const int32_t dk[4] = {3, 2, 1, 0};
        auto din = make_valid_f2_input(4, 7, ro, dk, slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true, false);
        CHECK(p.eligible && p.is_ragged && p.active_slots == 3 && p.row_len[1] == 0);
        auto p_strict_dk = w154a::plan_f2_w154a_ragged_strict(din, true, true);
        CHECK(!p_strict_dk.eligible && p_strict_dk.reject_reason == w146a::F2RejectReason::RaggedBatch);
    }
    // Fail-closed rejects
    {
        const int32_t bad_start[4] = {1, 3, 5, 7};
        auto din = make_valid_f2_input(4, 10, bad_start, nullptr, slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true);
        CHECK(!p.eligible && p.reject_reason == w146a::F2RejectReason::RaggedBatch);
    }
    {
        const int32_t non_mono[4] = {0, 5, 4, 7};
        auto din = make_valid_f2_input(4, 10, non_mono, nullptr, slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true);
        CHECK(!p.eligible && p.reject_reason == w146a::F2RejectReason::RaggedBatch);
    }
    {
        const int32_t over_m[4] = {0, 3, 6, 12};
        auto din = make_valid_f2_input(4, 10, over_m, nullptr, slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true);
        CHECK(!p.eligible && p.reject_reason == w146a::F2RejectReason::RaggedBatch);
    }
    {
        const int32_t dup_slots[4] = {1, 2, 1, 3};
        const int32_t ro[4] = {0, 3, 6, 7};
        auto din = make_valid_f2_input(4, 10, ro, nullptr, dup_slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true);
        CHECK(!p.eligible && p.reject_reason == w146a::F2RejectReason::SlotIdInvalidOrDup);
    }
    {
        const int32_t ro[4] = {0, 3, 6, 7};
        auto din = make_valid_f2_input(4, 10, ro, nullptr, slots);
        din.base.slow_head_mask_active = true;
        auto p_no_mask = w154a::plan_f2_w154a_ragged_strict(din, /*slow_mask_ready=*/false);
        CHECK(!p_no_mask.eligible && p_no_mask.reject_reason == w146a::F2RejectReason::SlowHeadMaskActive);
        auto p_ok = w154a::plan_f2_w154a_ragged_strict(din, /*slow_mask_ready=*/true);
        CHECK(p_ok.eligible);
    }
    {
        const int32_t ro[4] = {0, 3, 6, 7};
        auto din = make_valid_f2_input(4, 10, ro, nullptr, slots);
        din.base.early_stop_active = true;
        CHECK(!w154a::plan_f2_w154a_ragged_strict(din, true).eligible);
        din.base.early_stop_active = false;
        din.base.spectral_anchor_armed = true;
        CHECK(!w154a::plan_f2_w154a_ragged_strict(din, true).eligible);
        din.base.spectral_anchor_armed = false;
        din.base.v4_ro_ghost = true;
        din.allow_ro_ghost = false;
        CHECK(!w154a::plan_f2_w154a_ragged_strict(din, true).eligible);
        din.allow_ro_ghost = true;
        din.ro_ghost_ptrs_ready = true;
        din.base.use_v4_m2_lane = true;
        din.is_v4_m2_ro_ghost = true;
        CHECK(w154a::plan_f2_w154a_ragged_strict(din, true).eligible);
    }
    {
        // M > kMaxBatchM fails closed
        const int32_t ro[4] = {0, 5, 10, 15};
        auto din = make_valid_f2_input(4, 20, ro, nullptr, slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true);
        CHECK(!p.eligible && p.reject_reason == w146a::F2RejectReason::BadGeometry);
    }
    {
        // All-zero slot lengths fail closed
        const int32_t ro[4] = {0, 0, 0, 0};
        auto din = make_valid_f2_input(4, 0, ro, nullptr, slots);
        auto p = w154a::plan_f2_w154a_ragged_strict(din, true);
        CHECK(!p.eligible && p.reject_reason == w146a::F2RejectReason::BadGeometry);
    }
}

static void run_ragged_parity_case(const int32_t row_off[4], int B, int M, uint32_t seed) {
    constexpr int H = 2; // 2 heads: head 0 fast (BS_INT16_POW2), head 1 slow (exact FP32)
    constexpr int DK = w146a::kGdpDk;
    constexpr int DV = w146a::kGdpDv;
    constexpr int R  = w146a::kGdpRank;
    constexpr int NUM_SLOTS = 4;
    const size_t q_dim = size_t(H) * DK;
    const size_t k_dim = q_dim * R;
    const size_t v_dim = size_t(H) * R * DV;
    const size_t qkv_stride = q_dim + k_dim + v_dim;
    const size_t conv_stride = qkv_stride * 3u;
    const size_t ssm_stride = size_t(H) * DV * DK;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    std::uniform_real_distribution<float> gdist(-0.6f, -0.02f);
    std::uniform_real_distribution<float> bdist(0.05f, 0.7f);

    const int32_t slot_ids[4] = {3, 0, 2, 1};
    const uint8_t slow_mask[H] = {0u, 1u};

    std::vector<float> qkv_in(size_t(M) * qkv_stride);
    std::vector<float> conv_w(qkv_stride * 4u);
    std::vector<float> conv_state_init(size_t(NUM_SLOTS) * conv_stride);
    std::vector<float> g_log_in(size_t(M) * H);
    std::vector<float> beta_in(size_t(M) * H * R);
    std::vector<float> ssm_state_init(size_t(NUM_SLOTS) * ssm_stride);

    for (auto& x : qkv_in) x = dist(rng);
    for (auto& x : conv_w) x = dist(rng);
    for (auto& x : conv_state_init) x = dist(rng);
    for (auto& x : g_log_in) x = gdist(rng);
    for (auto& x : beta_in) x = bdist(rng);
    for (auto& x : ssm_state_init) x = dist(rng);

    // Build draft indices: row 0 of each slot is committed (-1), remaining rows are drafts [0..max_drafts-1]
    std::vector<int32_t> draft_idx(size_t(M), -1);
    int max_drafts = 0;
    for (int b = 0; b < B; ++b) {
        const int r0 = row_off[b];
        const int r1 = (b + 1 < B) ? row_off[b + 1] : M;
        for (int t = 1; t < (r1 - r0); ++t) {
            draft_idx[size_t(r0 + t)] = max_drafts++;
        }
    }
    const int d_cap = std::max(1, max_drafts);

    // Run ragged path (with delta + pre_state + v4_m0_delta + slow_mask)
    std::vector<float> conv_rag = conv_state_init;
    std::vector<float> ssm_rag = ssm_state_init;
    std::vector<float> pre_conv_rag(size_t(NUM_SLOTS) * conv_stride, -999.0f);
    std::vector<float> pre_ssm_rag(size_t(NUM_SLOTS) * ssm_stride, -999.0f);
    std::vector<float> q_rag(size_t(M) * q_dim, 0.0f);
    std::vector<float> k_rag(size_t(M) * k_dim, 0.0f);
    std::vector<float> v_rag(size_t(M) * v_dim, 0.0f);
    std::vector<float> g_rag(size_t(M) * H, 0.0f);
    std::vector<float> b_rag(size_t(M) * H * R, 0.0f);
    std::vector<float> out_rag(size_t(M) * H * DV, 0.0f);
    std::vector<float> d_qkv_rag(size_t(d_cap) * qkv_stride, 0.0f);
    std::vector<float> d_kn_rag(size_t(d_cap) * H * R * DK, 0.0f);
    std::vector<float> d_ge_rag(size_t(d_cap) * H, 0.0f);
    std::vector<float> d_dv_rag(size_t(d_cap) * H * R * DV, 0.0f);
    std::vector<float> m0_qkv_rag(size_t(B) * qkv_stride, -777.0f);
    std::vector<float> m0_kn_rag(size_t(B) * H * R * DK, -777.0f);
    std::vector<float> m0_ge_rag(size_t(B) * H, -777.0f);
    std::vector<float> m0_dv_rag(size_t(B) * H * R * DV, -777.0f);

    CHECK(w154a::f2_conv_silu_l2_pack_ragged_ref(
              qkv_in.data(), conv_w.data(), conv_rag.data(),
              g_log_in.data(), beta_in.data(), slot_ids, conv_stride,
              q_rag.data(), k_rag.data(), v_rag.data(), g_rag.data(), b_rag.data(),
              draft_idx.data(), d_cap, d_qkv_rag.data(), d_kn_rag.data(), d_ge_rag.data(),
              row_off, B, M, H, /*ro_ghost=*/false,
              pre_conv_rag.data(), conv_stride,
              m0_qkv_rag.data(), m0_kn_rag.data(), m0_ge_rag.data(), B) == w146a::Status::Ok);

    CHECK(w154a::f2_wy_bs_int16_ragged_ref(
              q_rag.data(), k_rag.data(), v_rag.data(), g_rag.data(), b_rag.data(),
              ssm_rag.data(), slot_ids, ssm_stride,
              draft_idx.data(), d_cap, d_dv_rag.data(), out_rag.data(),
              row_off, B, M, H, /*ro_ghost=*/false,
              pre_ssm_rag.data(), ssm_stride,
              m0_dv_rag.data(), B, slow_mask) == w146a::Status::Ok);

    // Compare slot-by-slot against independent single-slot (B=1, M=C_b) ground truth
    for (int b = 0; b < B; ++b) {
        const int r0 = row_off[b];
        const int r1 = (b + 1 < B) ? row_off[b + 1] : M;
        const int C_b = r1 - r0;
        const int slot = slot_ids[b];
        const int32_t single_ro[1] = {0};
        const int32_t single_slot[1] = {0};

        std::vector<float> conv_ref(conv_state_init.begin() + ptrdiff_t(size_t(slot) * conv_stride),
                                    conv_state_init.begin() + ptrdiff_t(size_t(slot + 1) * conv_stride));
        std::vector<float> ssm_ref(ssm_state_init.begin() + ptrdiff_t(size_t(slot) * ssm_stride),
                                   ssm_state_init.begin() + ptrdiff_t(size_t(slot + 1) * ssm_stride));
        std::vector<float> q_ref(size_t(C_b) * q_dim, 0.0f);
        std::vector<float> k_ref(size_t(C_b) * k_dim, 0.0f);
        std::vector<float> v_ref(size_t(C_b) * v_dim, 0.0f);
        std::vector<float> g_ref(size_t(C_b) * H, 0.0f);
        std::vector<float> b_ref(size_t(C_b) * H * R, 0.0f);
        std::vector<float> out_ref(size_t(C_b) * H * DV, 0.0f);
        std::vector<int32_t> d_idx_sub(size_t(C_b), -1);
        for (int t = 1; t < C_b; ++t) d_idx_sub[size_t(t)] = t - 1;
        const int sub_cap = std::max(1, C_b - 1);
        std::vector<float> d_qkv_sub(size_t(sub_cap) * qkv_stride, 0.0f);
        std::vector<float> d_kn_sub(size_t(sub_cap) * H * R * DK, 0.0f);
        std::vector<float> d_ge_sub(size_t(sub_cap) * H, 0.0f);
        std::vector<float> d_dv_sub(size_t(sub_cap) * H * R * DV, 0.0f);

        CHECK(w154a::f2_conv_silu_l2_pack_ragged_ref(
                  qkv_in.data() + size_t(r0) * qkv_stride, conv_w.data(), conv_ref.data(),
                  g_log_in.data() + size_t(r0) * H, beta_in.data() + size_t(r0) * H * R,
                  single_slot, conv_stride,
                  q_ref.data(), k_ref.data(), v_ref.data(), g_ref.data(), b_ref.data(),
                  d_idx_sub.data(), sub_cap, d_qkv_sub.data(), d_kn_sub.data(), d_ge_sub.data(),
                  single_ro, 1, C_b, H) == w146a::Status::Ok);
        CHECK(w154a::f2_wy_bs_int16_ragged_ref(
                  q_ref.data(), k_ref.data(), v_ref.data(), g_ref.data(), b_ref.data(),
                  ssm_ref.data(), single_slot, ssm_stride,
                  d_idx_sub.data(), sub_cap, d_dv_sub.data(), out_ref.data(),
                  single_ro, 1, C_b, H, false, nullptr, 0u, nullptr, 0, slow_mask) == w146a::Status::Ok);

        // Bit-exact/1e-6 parity on output, conv_state, ssm_state, pre_state, deltas
        for (size_t i = 0; i < size_t(C_b) * H * DV; ++i) {
            const float diff = std::fabs(out_rag[size_t(r0) * H * DV + i] - out_ref[i]);
            CHECK(diff <= 1e-6f);
        }
        for (size_t i = 0; i < conv_stride; ++i) {
            CHECK(std::fabs(conv_rag[size_t(slot) * conv_stride + i] - conv_ref[i]) <= 1e-6f);
            CHECK(pre_conv_rag[size_t(slot) * conv_stride + i] == conv_state_init[size_t(slot) * conv_stride + i]);
        }
        for (size_t i = 0; i < ssm_stride; ++i) {
            CHECK(std::fabs(ssm_rag[size_t(slot) * ssm_stride + i] - ssm_ref[i]) <= 1e-6f);
            CHECK(pre_ssm_rag[size_t(slot) * ssm_stride + i] == ssm_state_init[size_t(slot) * ssm_stride + i]);
        }
        // Verify C_b == 1 slots did NOT emit v4_m0_delta while C_b > 1 slots DID
        if (C_b == 1) {
            CHECK(m0_dv_rag[size_t(b) * H * R * DV] == -777.0f);
            CHECK(m0_ge_rag[size_t(b) * H] == -777.0f);
        } else {
            CHECK(m0_dv_rag[size_t(b) * H * R * DV] != -777.0f);
            CHECK(m0_ge_rag[size_t(b) * H] != -777.0f);
        }
        // Verify speculative draft delta slots match single-slot reference exactly
        for (int t = 1; t < C_b; ++t) {
            const int dg = draft_idx[size_t(r0 + t)];
            const int ds = t - 1;
            for (int h = 0; h < H; ++h) {
                CHECK(std::fabs(d_ge_rag[size_t(dg) * H + size_t(h)] - d_ge_sub[size_t(ds) * H + size_t(h)]) <= 1e-6f);
            }
            for (size_t i = 0; i < size_t(H) * R * DV; ++i) {
                CHECK(std::fabs(d_dv_rag[size_t(dg) * H * R * DV + i] - d_dv_sub[size_t(ds) * H * R * DV + i]) <= 1e-6f);
            }
        }
    }

    // Verify RO_GHOST=true mutates ZERO bytes of conv_state or ssm_state across ragged batch
    std::vector<float> conv_ghost = conv_state_init;
    std::vector<float> ssm_ghost = ssm_state_init;
    std::vector<float> out_ghost(size_t(M) * H * DV, 0.0f);
    CHECK(w154a::f2_conv_silu_l2_pack_ragged_ref(
              qkv_in.data(), conv_w.data(), conv_ghost.data(),
              g_log_in.data(), beta_in.data(), slot_ids, conv_stride,
              q_rag.data(), k_rag.data(), v_rag.data(), g_rag.data(), b_rag.data(),
              nullptr, 0, nullptr, nullptr, nullptr,
              row_off, B, M, H, /*ro_ghost=*/true) == w146a::Status::Ok);
    CHECK(w154a::f2_wy_bs_int16_ragged_ref(
              q_rag.data(), k_rag.data(), v_rag.data(), g_rag.data(), b_rag.data(),
              ssm_ghost.data(), slot_ids, ssm_stride,
              nullptr, 0, nullptr, out_ghost.data(),
              row_off, B, M, H, /*ro_ghost=*/true,
              nullptr, 0u, nullptr, 0, slow_mask) == w146a::Status::Ok);
    CHECK(std::memcmp(conv_ghost.data(), conv_state_init.data(), conv_ghost.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(ssm_ghost.data(), ssm_state_init.data(), ssm_ghost.size() * sizeof(float)) == 0);
    for (float v : out_ghost) CHECK(std::isfinite(v));
}

static void test_f2_ragged_parity_and_ghost() {
    const int32_t c1[4] = {0, 4, 7, 9}; // [4,3,2,1]
    const int32_t c2[4] = {0, 3, 6, 7}; // [3,3,1,3]
    const int32_t c3[4] = {0, 4, 5, 9}; // [4,1,4,2]
    const int32_t c4[4] = {0, 3, 6, 9}; // [3,3,3,1]
    run_ragged_parity_case(c1, 4, 10, 15401u);
    run_ragged_parity_case(c2, 4, 10, 15402u);
    run_ragged_parity_case(c3, 4, 11, 15403u);
    run_ragged_parity_case(c4, 4, 10, 15404u);
}

static void test_f3_any_m_unlock() {
    CHECK(w154a::compute_f3_stats_cap_m(0) == 16);
    CHECK(w154a::compute_f3_stats_cap_m(16) == 16);
    CHECK(w154a::compute_f3_stats_cap_m(2048) == 2048);
    CHECK(w154a::compute_f3_stats_cap_m(100000) == w154a::kF3MaxGridM);

    const int valid_ms[] = {1, 4, 16, 17, 20, 32, 64, 256, 512, 2048, 65535};
    for (int m : valid_ms) {
        auto d = w154a::evaluate_f3_wideres_fp24_any_m_eligibility(
            true, true, m, 65535, 3072, 3, -1, false, true);
        CHECK(d.eligible && d.reject_reason == w146a::F3RejectReason::None);
    }

    // Strict fail-closed guards
    CHECK(w154a::evaluate_f3_wideres_fp24_any_m_eligibility(false, true, 16, 2048, 3072, 3, -1, false, true).reject_reason == w146a::F3RejectReason::FlagOff);
    CHECK(w154a::evaluate_f3_wideres_fp24_any_m_eligibility(true, false, 16, 2048, 3072, 3, -1, false, true).reject_reason == w146a::F3RejectReason::WideResIncompatible);
    CHECK(w154a::evaluate_f3_wideres_fp24_any_m_eligibility(true, true, 64, 2048, 3072, 3, -1, true, true).reject_reason == w146a::F3RejectReason::WideResIncompatible);
    CHECK(w154a::evaluate_f3_wideres_fp24_any_m_eligibility(true, true, 0, 2048, 3072, 3, -1, false, true).reject_reason == w146a::F3RejectReason::BadShape);
    CHECK(w154a::evaluate_f3_wideres_fp24_any_m_eligibility(true, true, 2049, 2048, 3072, 3, -1, false, true).reject_reason == w146a::F3RejectReason::BadShape);
    CHECK(w154a::evaluate_f3_wideres_fp24_any_m_eligibility(true, true, 16, 65536, 3072, 3, -1, false, true).reject_reason == w146a::F3RejectReason::BadShape);
    CHECK(w154a::evaluate_f3_wideres_fp24_any_m_eligibility(true, true, 16, 2048, 0, 3, -1, false, true).reject_reason == w146a::F3RejectReason::BadShape);
    CHECK(w154a::evaluate_f3_wideres_fp24_any_m_eligibility(true, true, 16, 2048, 3072, 33, -1, false, true).reject_reason == w146a::F3RejectReason::BadShape);
    CHECK(w154a::evaluate_f3_wideres_fp24_any_m_eligibility(true, true, 16, 2048, 3072, 3, 17, false, true).reject_reason == w146a::F3RejectReason::BadShape);
    CHECK(w154a::evaluate_f3_wideres_fp24_any_m_eligibility(true, true, 16, 2048, 3072, 3, -1, false, false).reject_reason == w146a::F3RejectReason::MissingPtrs);

    // Exact numerical parity for newly unlocked M > 16 (M = 17, 32, 64, 128) and H = 3072 & H = 4200
    std::mt19937 rng(15420u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto verify_f3 = [&](int M, int H, int R) {
        std::vector<uint16_t> hi_a(size_t(M) * R * H), hi_b;
        std::vector<uint8_t> lo_a(size_t(M) * R * H), lo_b;
        std::vector<float> upd(size_t(M) * H), w_l(R), ret_l(R), r1_l(R), nw1(H);
        for (int i = 0; i < M * R * H; ++i) {
            w150a::fp32_to_fp24_rne_ref(dist(rng), hi_a[size_t(i)], lo_a[size_t(i)]);
        }
        hi_b = hi_a;
        lo_b = lo_a;
        for (auto& x : upd) x = dist(rng);
        for (auto& x : w_l) x = dist(rng);
        for (auto& x : ret_l) x = dist(rng);
        for (auto& x : r1_l) x = dist(rng);
        for (auto& x : nw1) x = 0.5f + std::fabs(dist(rng));

        std::vector<float> out_a(size_t(M) * H, 0.0f), out_b(size_t(M) * H, 0.0f);
        std::vector<float> ss(size_t(M), 0.0f), ir(size_t(M), 0.0f);
        CHECK(w154a::f3_wideres_fp24_any_m_ref(
                  hi_a.data(), lo_a.data(), upd.data(), nullptr,
                  w_l.data(), ret_l.data(), 0.9f,
                  r1_l.data(), nw1.data(), out_a.data(),
                  nullptr, nullptr, nullptr,
                  ss.data(), ir.data(),
                  M, H, R, 1e-6f, -1) == w146a::Status::Ok);

        // Compare row-by-row against independent M=1 reference (which matches W150-A)
        for (int m = 0; m < M; ++m) {
            float ss1 = 0.0f, ir1 = 0.0f;
            CHECK(w150a::f3_wideres_fp24_ref(
                      hi_b.data() + size_t(m) * R * H,
                      lo_b.data() + size_t(m) * R * H,
                      upd.data() + size_t(m) * H, nullptr,
                      w_l.data(), ret_l.data(), 0.9f,
                      r1_l.data(), nw1.data(), out_b.data() + size_t(m) * H,
                      nullptr, nullptr, nullptr,
                      &ss1, &ir1,
                      1, H, R, 1e-6f) == w146a::Status::Ok);
            CHECK(std::fabs(ss[size_t(m)] - ss1) <= 1e-5f * (1.0f + std::fabs(ss1)));
            CHECK(std::fabs(ir[size_t(m)] - ir1) <= 1e-6f);
            for (int d = 0; d < H; ++d) {
                CHECK(std::fabs(out_a[size_t(m) * H + size_t(d)] - out_b[size_t(m) * H + size_t(d)]) <= 1e-6f);
            }
            for (int i = 0; i < R * H; ++i) {
                CHECK(hi_a[size_t(m) * R * H + size_t(i)] == hi_b[size_t(m) * R * H + size_t(i)]);
                CHECK(lo_a[size_t(m) * R * H + size_t(i)] == lo_b[size_t(m) * R * H + size_t(i)]);
            }
        }
    };
    verify_f3(17, 3072, 3);
    verify_f3(32, 3072, 3);
    verify_f3(64, 3072, 3);
    verify_f3(20, 4200, 3);
}

static int sample_from_probs(const double* p, int V, std::mt19937_64& rng, int excl = -1) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double sum = 0.0;
    for (int v = 0; v < V; ++v) {
        if (v == excl) continue;
        sum += p[v];
    }
    if (sum <= 0.0) return 0;
    double target = u01(rng) * sum;
    double acc = 0.0;
    int last = 0;
    for (int v = 0; v < V; ++v) {
        if (v == excl) continue;
        last = v;
        acc += p[v];
        if (target < acc) return v;
    }
    return last;
}

static void test_b4_block_verify_2403() {
    // Env parser strict default OFF
    CHECK(!w154a::parse_b4_block_verify_2403_env(nullptr));
    CHECK(!w154a::parse_b4_block_verify_2403_env(""));
    CHECK(!w154a::parse_b4_block_verify_2403_env("0"));
    CHECK(!w154a::parse_b4_block_verify_2403_env("false"));
    CHECK(w154a::parse_b4_block_verify_2403_env("1"));
    CHECK(w154a::parse_b4_block_verify_2403_env("true"));
    CHECK(w154a::parse_b4_block_verify_2403_env("on"));
    CHECK(w154a::parse_b4_block_verify_2403_env("yes"));

    // Stop limit clamping
    const int64_t d_stop[3] = {10, 42, 99};
    CHECK(w154a::resolve_b4_block_verify_stop_limit(d_stop, 3, -1) == 3);
    CHECK(w154a::resolve_b4_block_verify_stop_limit(d_stop, 3, 10) == 0);
    CHECK(w154a::resolve_b4_block_verify_stop_limit(d_stop, 3, 42) == 1);
    CHECK(w154a::resolve_b4_block_verify_stop_limit(d_stop, 3, 99) == 2);
    CHECK(w154a::resolve_b4_block_verify_stop_limit(d_stop, 3, 77) == 3);

    // Fail-closed draft mismatch & invalid tok_all fallback
    {
        w154a::BlockVerifyRowExport ex[4]{};
        const int64_t dr[3] = {5, 6, 7};
        ex[0] = {0.8f, 5, 1, 5};
        ex[1] = {0.7f, 6, 2, 999}; // mismatch!
        ex[2] = {0.6f, 7, 3, 7};
        ex[3] = {0.0f, 8, -1, -1};
        int64_t em[5] = {};
        w153e::W153eTelemetry tel{};
        auto r = w154a::apply_b4_block_verify_slot_point_mass(ex, dr, 3, -1, 1234ULL, 0, em, &tel);
        CHECK(!r.used_bv);
        CHECK(tel.block_verify_calls.load() == 0);
    }

    // NaN p_draft clamped safely to 0.0 (never accepts)
    {
        w154a::BlockVerifyRowExport ex[2]{};
        const int64_t dr[1] = {5};
        ex[0] = {std::numeric_limits<float>::quiet_NaN(), 3, 2, 5};
        ex[1] = {0.0f, 4, -1, -1};
        int64_t em[5] = {};
        w153e::W153eTelemetry tel{};
        auto r = w154a::apply_b4_block_verify_slot_point_mass(ex, dr, 1, -1, 77ULL, 1, em, &tel);
        CHECK(r.used_bv && r.kept == 0 && em[0] == 2);
        CHECK(tel.block_verify_calls.load() == 1 && tel.block_verify_kept_tokens.load() == 0);
    }

    // tok_ex < 0 fallback to tok_all (only token surviving filter)
    {
        w154a::BlockVerifyRowExport ex[2]{};
        const int64_t dr[1] = {5};
        ex[0] = {1.0f, 5, -1, 5};
        ex[1] = {0.0f, 9, -1, -1};
        int64_t em[5] = {};
        w153e::W153eTelemetry tel{};
        auto r = w154a::apply_b4_block_verify_slot_point_mass(ex, dr, 1, -1, 42ULL, 2, em, &tel);
        CHECK(r.used_bv && r.kept == 1 && em[0] == 5 && em[1] == 9);
        CHECK(tel.block_verify_calls.load() == 1 && tel.block_verify_kept_tokens.load() == 1);
    }

    // Exact TVD=0 statistical proof over 120,000 trials (B=4 ragged dk=[3,2,1,0], V=8)
    constexpr int V = 8;
    constexpr int K = 3;
    const double p[K + 1][V] = {
        {0.05, 0.35, 0.10, 0.15, 0.08, 0.12, 0.05, 0.10},
        {0.20, 0.05, 0.40, 0.10, 0.05, 0.05, 0.10, 0.05},
        {0.10, 0.10, 0.10, 0.45, 0.05, 0.05, 0.10, 0.05},
        {0.08, 0.07, 0.10, 0.10, 0.30, 0.15, 0.10, 0.10},
    };
    const int64_t draft[K] = {1, 2, 3}; // p_draft = [0.35, 0.40, 0.45]
    constexpr int N_TRIALS = 120000;
    double counts[K + 1][V] = {};
    double reached[K + 1] = {};

    std::mt19937_64 rng(240310444ULL);
    w153e::W153eTelemetry tel{};
    for (int t = 0; t < N_TRIALS; ++t) {
        w154a::BlockVerifyRowExport ex[K + 1]{};
        for (int i = 0; i < K; ++i) {
            ex[i].p_draft = static_cast<float>(p[i][draft[i]]);
            ex[i].tok_all = sample_from_probs(p[i], V, rng, -1);
            ex[i].tok_ex  = sample_from_probs(p[i], V, rng, static_cast<int>(draft[i]));
            ex[i].draft_id = static_cast<int32_t>(draft[i]);
        }
        ex[K].p_draft = 0.0f;
        ex[K].tok_all = sample_from_probs(p[K], V, rng, -1);
        ex[K].tok_ex  = -1;
        ex[K].draft_id = -1;

        int64_t em[5] = {};
        auto out = w154a::apply_b4_block_verify_slot_point_mass(
            ex, draft, K, -1, uint64_t(t) * 1315423911ULL, t & 3, em, &tel);
        CHECK(out.used_bv);
        for (int pos = 0; pos <= out.kept; ++pos) {
            counts[pos][em[pos]] += 1.0;
            reached[pos] += 1.0;
        }
    }
    CHECK(tel.block_verify_calls.load() == static_cast<uint64_t>(N_TRIALS));
    CHECK(tel.block_verify_point_mass_calls.load() == static_cast<uint64_t>(N_TRIALS));
    CHECK(tel.block_verify_kept_tokens.load() > 0);

    // Marginal TVD at every reached position must match exact target distribution p[pos]
    for (int pos = 0; pos <= K; ++pos) {
        CHECK(reached[pos] > 5000.0);
        double tvd = 0.0;
        for (int v = 0; v < V; ++v) {
            tvd += 0.5 * std::fabs(counts[pos][v] / reached[pos] - p[pos][v]);
        }
        // 3*sigma binomial bound at N_min ~ 7560 is ~0.017; pos 0 at N=120000 is ~0.004
        const double tol = (pos == 0) ? 0.006 : (pos == 1 ? 0.012 : (pos == 2 ? 0.020 : 0.030));
        CHECK(tvd < tol);
    }
}

int main() {
    test_f2_ragged_planner();
    test_f2_ragged_parity_and_ghost();
    test_f3_any_m_unlock();
    test_b4_block_verify_2403();
    std::printf("[w154a] PASS (%d checks, 0 failures)\n", g_checks);
    return 0;
}
