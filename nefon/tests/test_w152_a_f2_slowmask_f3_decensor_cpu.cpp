// ============================================================================
// Wave-152-A CPU Verification Suite (0% GPU, strict -Wall -Wextra -Werror
// -Wpedantic -UNDEBUG, GCC ASan+UBSan + Clang -O3). Executes the REAL gfx1100
// device bodies (same source text compiled into nemochonk_kernels.cu) lane-by-lane
// through tests/cpu_lanes.hpp, next to scalar references and an independent oracle.
//   1. F2 planner: `slow_head_mask_active` ACCEPTED when the per-layer byte mask is
//      resident; every other W151-B reject reason delegated verbatim.
//   2. F2 64-step B=4 M=12 mixed commit/rollback + ro_ghost with the SHIPPED
//      production mask (gdp_spectral_anchor_mask_96b.bin: 537/768 slow heads,
//      12..21 per layer, rotated through all 32 layers): slow heads match the
//      pure-FP32 oracle to <= 1e-6, fast heads to <= 1.5e-4 (BS-INT16), 0 token
//      errors, 0 bytes mutated during ro_ghost.
//   3. F2 real kernel body on CPU lanes (full 24-head layer, 13- and 21-slow-head
//      layers): masked vs unmasked run is BIT-IDENTICAL for every fast head
//      (out / committed state / delta_dv / m0_dv / ghost readout) and slow heads
//      match the oracle to <= 1e-6.
//   4. F3 WideRes FP24 + decensor (B=4 M=12 H=3072 R=3): the decensor-fused row is
//      0 ULP against the live W74 Track-4A row and <= 1e-6 against the standalone
//      3-launch legacy path; decensor is proven NOT skipped; 0 OOB (guards + ASan).
//      Also proves the live F3 kernel's semantics == the mixer-side legacy fallback
//      `wr_write_dual_read` (both decensor-free), which is why dec.valid() is no
//      longer a reject at that site.
//   5. graph_any_order classification of the W152-A kernels (Main, non-opaque).
//   6. F3 eligibility (mixer-site and decensor-site) fail-closed matrix.
// ============================================================================

#include "cpu_lanes.hpp"
#define HF_WIDE_RES_FUSED_CPU_TEST 1
#define HF_W152A_CPU_TEST 1
#include "nemochonk_w152_a_f2_slowmask_f3_decensor.hpp"
#include "graph_any_order.hpp"
#include "graph_tail_fusion.hpp"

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

using namespace hf::nemochonk;      // w145c / w146a / w150a / w151b / w74_fused namespace names
using namespace hf::nemochonk::w152a;
using hf::nemochonk::w146a::F2RejectReason;
using hf::nemochonk::w146a::F3RejectReason;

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
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(static_cast<double>(lo) + u * static_cast<double>(hi - lo));
    }
};

// ---------------------------------------------------------------------------
// Shipped production companion mask: gdp_spectral_anchor_mask_96b.bin (96 B =
// little-endian uint32_t[24]), bit (l * 24 + h) of head (l, h) = slow anchor head.
// [M] read-only from /mnt/models/companions/gdp_spectral_anchor_v75s/: 537 / 768
// heads set, 12..21 per layer (NOT 79: 79 is the W146-D Kahan kernel's own cap).
// ---------------------------------------------------------------------------
constexpr uint32_t kProdMaskWords[24] = {
    0x3E7C0727u, 0x69FB069Eu, 0x8271BF7Au, 0xFFBFF79Au, 0x49EDC197u, 0x6A2F36BFu,
    0x4DF36AF2u, 0x3CAEEC3Au, 0xFDF5FBF3u, 0x74F67BEFu, 0xE7EFF5FBu, 0xB8DBFBFCu,
    0xFCF7FFB9u, 0x3EB485FFu, 0xFEEF7FFCu, 0x6FEFBA4Du, 0xEDDFF77Bu, 0xDFFFE6FBu,
    0xFF62D3F1u, 0x7D7CAFB9u, 0xFF59EB6Fu, 0xFDFA7F31u, 0x7D6BFA3Fu, 0xEBF77D9Fu,
};

void expand_prod_mask(uint8_t* out_bytes /* [32*24] */) noexcept {
    for (int l = 0; l < kSpectralAnchorLayers; ++l) {
        for (int h = 0; h < kSpectralAnchorHeads; ++h) {
            const int bit = l * kSpectralAnchorHeads + h;
            out_bytes[bit] = static_cast<uint8_t>((kProdMaskWords[bit >> 5] >> (bit & 31)) & 1u);
        }
    }
}

int layer_slow_count(const uint8_t* mask, int layer) noexcept {
    int n = 0;
    for (int h = 0; h < kSpectralAnchorHeads; ++h) n += (mask[layer * kSpectralAnchorHeads + h] != 0) ? 1 : 0;
    return n;
}

// Independent ground-truth FP32 Householder-R forward recurrence for 1 token
// against a frozen FP32 state (algebraic twin of the kernel's backward-adjoint ghost readout).
void single_tok_forward_householder_fp32(
    const float* s0_h, const float* q, const float* k_r, const float* v_r, float g_log,
    const float* beta_r, float* out_h, int DK, int DV, int R) noexcept
{
    std::vector<double> s(s0_h, s0_h + static_cast<size_t>(DV * DK));
    const float ge = std::exp(std::min(std::isfinite(g_log) ? g_log : 0.0f, 0.0f));
    for (double& x : s) x *= static_cast<double>(ge);
    for (int u = 0; u < R; ++u) {
        const float bu = std::isfinite(beta_r[u]) ? beta_r[u] : 0.0f;
        const float* ku = k_r + static_cast<size_t>(u * DK);
        const float* vu = v_r + static_cast<size_t>(u * DV);
        for (int r = 0; r < DV; ++r) {
            double* sr = s.data() + static_cast<size_t>(r * DK);
            double p = 0.0;
            for (int c = 0; c < DK; ++c) p += sr[c] * static_cast<double>(ku[c]);
            const double dv = static_cast<double>(bu) * (static_cast<double>(vu[r]) - p);
            for (int c = 0; c < DK; ++c) sr[c] += dv * static_cast<double>(ku[c]);
        }
    }
    for (int r = 0; r < DV; ++r) {
        const double* sr = s.data() + static_cast<size_t>(r * DK);
        double o = 0.0;
        for (int c = 0; c < DK; ++c) o += sr[c] * static_cast<double>(q[c]);
        out_h[r] = static_cast<float>(o);
    }
}

// ---------------------------------------------------------------------------
// 1. F2 planner
// ---------------------------------------------------------------------------
void test_f2_planner_accepts_slow_mask() {
    constexpr int B = 4, C = 3, M = B * C;
    const int32_t row_off[B] = {0, 3, 6, 9};
    const int32_t slot_dk[B] = {2, 2, 2, 2};
    const int32_t slot_ids[B] = {3, 1, 0, 2};

    F2W151bStrictInput in{};
    in.base.flag_on = true;
    in.base.ptrs_ready = true;
    in.base.gdp_ordinal = 3;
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
    in.save_v4_pre_state = true;
    in.pre_state_ptrs_ready = true;
    in.save_v4_m0_delta = true;
    in.v4_m0_delta_ready = true;
    in.v4_m0_delta_max_drafts = B;
    in.base.slow_head_mask_active = true; // live B=4 shape with the shipped mask

    // THE unlock: W151-B rejects SlowHeadMaskActive, W152-A accepts when the mask is resident.
    {
        const auto p151 = w151b::plan_f2_w151b_strict(in);
        assert(!p151.eligible && p151.reject_reason == F2RejectReason::SlowHeadMaskActive);
    }
    {
        const auto p = plan_f2_w152a_strict(in, /*slow_head_mask_ready=*/true);
        assert(p.eligible && p.status == Status::Ok && p.reject_reason == F2RejectReason::None);
        assert(p.B == B && p.C == C);
    }
    // Fail closed when the mask is active but not resident.
    {
        const auto p = plan_f2_w152a_strict(in, /*slow_head_mask_ready=*/false);
        assert(!p.eligible && p.status == Status::NullPointer && p.reject_reason == F2RejectReason::MissingPtrs);
    }
    // Mask absent: ready flag is irrelevant, identical to W151-B.
    {
        in.base.slow_head_mask_active = false;
        const auto a = plan_f2_w152a_strict(in, false);
        const auto b = w151b::plan_f2_w151b_strict(in);
        assert(a.eligible && b.eligible && a.status == b.status && a.reject_reason == b.reject_reason &&
               a.B == b.B && a.C == b.C);
        in.base.slow_head_mask_active = true;
    }
    // Every OTHER W151-B reject reason is delegated verbatim (mask active + ready).
    struct Case { void (*mut)(F2W151bStrictInput&); F2RejectReason want; };
    const Case cases[] = {
        {[](F2W151bStrictInput& x) { x.base.flag_on = false; }, F2RejectReason::FlagOff},
        {[](F2W151bStrictInput& x) { x.base.ptrs_ready = false; }, F2RejectReason::MissingPtrs},
        {[](F2W151bStrictInput& x) { x.base.gdp_ordinal = 32; }, F2RejectReason::BadLayerOrdinal},
        {[](F2W151bStrictInput& x) { x.base.v4_ro_ghost = true; x.allow_ro_ghost = false; x.ro_ghost_ptrs_ready = false; }, F2RejectReason::V4RoGhost},
        {[](F2W151bStrictInput& x) { x.base.early_stop_active = true; }, F2RejectReason::EarlyStopActive},
        {[](F2W151bStrictInput& x) { x.base.spectral_anchor_armed = true; }, F2RejectReason::SpectralAnchorArmed},
        {[](F2W151bStrictInput& x) { x.base.CK = 8; }, F2RejectReason::BadGeometry},
        {[](F2W151bStrictInput& x) { const_cast<int32_t*>(x.base.row_off)[2] = 7; }, F2RejectReason::RaggedBatch},
        {[](F2W151bStrictInput& x) { x.base.use_v4_m2_lane = true; }, F2RejectReason::V4M2Lane},
        {[](F2W151bStrictInput& x) { x.base.save_spec_hist = true; }, F2RejectReason::SaveSpecHist},
        {[](F2W151bStrictInput& x) { x.delta_ptrs_ready = false; }, F2RejectReason::BatchDeltaActive},
        {[](F2W151bStrictInput& x) { x.v4_m0_delta_max_drafts = 1; }, F2RejectReason::BatchDeltaActive},
    };
    for (const Case& c : cases) {
        F2W151bStrictInput x = in;
        c.mut(x);
        F2W151bStrictInput ref = x;
        ref.base.slow_head_mask_active = false;
        const auto a = plan_f2_w152a_strict(x, true);
        const auto b = w151b::plan_f2_w151b_strict(ref);
        assert(!a.eligible);
        assert(a.reject_reason == c.want && a.reject_reason == b.reject_reason && a.status == b.status);
        // restore row_off damage
        const_cast<int32_t*>(row_off)[2] = 6;
    }
    // ro_ghost armed (true read-only ghost with the m2 lane) + slow mask -> accepted.
    {
        F2W151bStrictInput x = in;
        x.base.v4_ro_ghost = true;
        x.allow_ro_ghost = true;
        x.ro_ghost_ptrs_ready = true;
        x.base.use_v4_m2_lane = true;
        x.is_v4_m2_ro_ghost = true;
        const auto p = plan_f2_w152a_strict(x, true);
        assert(p.eligible && p.status == Status::Ok);
    }
    // Per-layer slice helper.
    std::vector<uint8_t> mask(kSpectralAnchorBytes);
    expand_prod_mask(mask.data());
    assert(layer_slow_count(mask.data(), 3) == 13 && layer_slow_count(mask.data(), 19) == 21);
    int total = 0;
    for (int l = 0; l < 32; ++l) total += layer_slow_count(mask.data(), l);
    assert(total == 537);
    assert(slow_head_mask_layer(mask.data(), 32, 24, 3) == mask.data() + 72);
    assert(slow_head_mask_layer(mask.data(), 32, 24, 32) == nullptr);
    assert(slow_head_mask_layer(nullptr, 32, 24, 0) == nullptr);
    assert(slow_head_mask_has_any(mask.data(), mask.size()));
    assert(!slow_head_mask_has_any(nullptr, 24));
    assert(kF2WyLdsBytes == 25536);
    std::printf("[PASS] test_f2_planner_accepts_slow_mask (13/13 other reject reasons identical, shipped mask 537/768)\n");
}

// ---------------------------------------------------------------------------
// Shared F2 64-step fixture (B=4, C=3, M=12, full 24-head layer)
// ---------------------------------------------------------------------------
constexpr int    kB = 4, kC = 3, kM = kB * kC, kH = kGdpHeads;
constexpr int    kDK = kGdpDk, kDV = kGdpDv, kR = kGdpRank;
constexpr size_t kQDim = static_cast<size_t>(kH) * kDK;
constexpr size_t kKDim = kQDim * kR;
constexpr size_t kVDim = static_cast<size_t>(kH) * kR * kDV;
constexpr size_t kGDim = kH;
constexpr size_t kBetaDim = static_cast<size_t>(kH) * kR;
constexpr size_t kSsmStride = static_cast<size_t>(kH) * kDV * kDK; // per slot
constexpr int    kMaxSlots = 4;
constexpr int    kMaxDrafts = kB * (kC - 1);
constexpr size_t kOutStride = static_cast<size_t>(kM) * kH * kDV;
constexpr int32_t kSlotIds[kB] = {2, 0, 3, 1};

struct F2Fixture {
    std::vector<float> q, k, v, g, beta;     // packed F2 buffers [M, ...]
    std::vector<float> ssm;                  // [4 slots][H*DV*DK]
    std::vector<float> pre_ssm;              // [4 slots][H*DV*DK]
    std::vector<float> out, out_ref, out_oracle;
    std::vector<float> d_dv, m0_dv;
    std::vector<float> ssm_oracle;
    int32_t draft_idx[kM];
    std::vector<uint8_t> mask;               // [32*24] shipped mask
    explicit F2Fixture(uint64_t seed) : mask(static_cast<size_t>(kSpectralAnchorBytes)) {
        q.resize(kM * kQDim); k.resize(kM * kKDim); v.resize(kM * kVDim);
        g.resize(kM * kGDim); beta.resize(kM * kBetaDim);
        ssm.assign(kMaxSlots * kSsmStride, 0.0f);
        pre_ssm.assign(kMaxSlots * kSsmStride, -999.0f);
        out.assign(kOutStride, 0.0f); out_ref.assign(kOutStride, 0.0f); out_oracle.assign(kOutStride, 0.0f);
        d_dv.assign(kMaxDrafts * kVDim, 0.0f); m0_dv.assign(kB * kVDim, 0.0f);
        ssm_oracle.assign(kMaxSlots * kSsmStride, 0.0f);
        expand_prod_mask(mask.data());
        SplitMix64 rng(seed);
        for (float& x : ssm) x = rng.uniform(-0.2f, 0.2f);
        // Spectral-anchor heads carry tiny CDER decays: give slow heads a mixed-scale state so the
        // FP32 path is actually exercised (values spanning ~1e-6 .. 1e-1 within a row).
        for (int s = 0; s < kMaxSlots; ++s) {
            for (int h = 0; h < kH; ++h) {
                if (mask[static_cast<size_t>(h)] == 0) continue; // layer-0 pattern
                float* base = ssm.data() + s * kSsmStride + h * kDV * kDK;
                for (int i = 0; i < kDV * kDK; ++i) {
                    base[i] = (i % 7 == 0) ? rng.uniform(0.05f, 0.2f) : rng.uniform(-1e-6f, 1e-6f);
                }
            }
        }
    }
    void randomize_step(SplitMix64& rng, int step) {
        for (float& x : q) x = rng.uniform(-0.6f, 0.6f);
        for (float& x : k) x = rng.uniform(-0.5f, 0.5f);
        for (float& x : v) x = rng.uniform(-0.5f, 0.5f);
        for (float& x : g) x = rng.uniform(-0.4f, -0.01f);
        for (float& x : beta) x = rng.uniform(0.05f, 0.95f);
        // Live scale: the conv pack L2-normalizes every q row (x inv_sqrt_dk) and k row, so the
        // WY dot products and readouts are O(1) (absolute 1e-6 == relative ~1e-6).
        auto l2n = [&](std::vector<float>& buf, int rows, float extra) {
            for (int r = 0; r < rows; ++r) {
                float* row = buf.data() + static_cast<size_t>(r) * kDK;
                double sq = 0.0;
                for (int c = 0; c < kDK; ++c) sq += static_cast<double>(row[c]) * row[c];
                const float inv = static_cast<float>(1.0 / std::sqrt(sq + 1e-6)) * extra;
                for (int c = 0; c < kDK; ++c) row[c] *= inv;
            }
        };
        l2n(q, static_cast<int>(q.size() / kDK), hf::nemochonk::w146a::kInvSqrtDk128);
        l2n(k, static_cast<int>(k.size() / kDK), 1.0f);
        int d_cnt = 0;
        for (int b = 0; b < kB; ++b) {
            const bool rollback = ((step + b) & 1) != 0;
            draft_idx[b * kC + 0] = -1;
            draft_idx[b * kC + 1] = rollback ? d_cnt++ : -1;
            draft_idx[b * kC + 2] = d_cnt++;
        }
    }
};

// Compare `out` against the oracle per head class of a layer mask.
struct HeadErr { double slow_max = 0.0; double fast_max = 0.0; long slow_n = 0; long fast_n = 0; };
HeadErr classify_err(const float* got, const float* want, const uint8_t* layer_mask) {
    HeadErr e{};
    for (int m = 0; m < kM; ++m) {
        for (int h = 0; h < kH; ++h) {
            const bool slow = layer_mask[h] != 0;
            for (int r = 0; r < kDV; ++r) {
                const size_t i = (static_cast<size_t>(m) * kH + h) * kDV + r;
                const double err = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
                if (slow) { e.slow_max = std::max(e.slow_max, err); ++e.slow_n; }
            else       { e.fast_max = std::max(e.fast_max, err); ++e.fast_n; }
            }
        }
    }
    return e;
}

// ---------------------------------------------------------------------------
// 2. 64-step B=4 M=12 mixed commit/rollback + ro_ghost, shipped mask, all 32 layers
// ---------------------------------------------------------------------------
void test_f2_64step_b4_m12_commit_rollback_ro_ghost_shipped_mask() {
    F2Fixture fx(0x152A00F2ULL);
    SplitMix64 rng(0x152A6475EULL);
    double slow_commit_max = 0.0, fast_commit_max = 0.0;
    double slow_state_max = 0.0, fast_state_max = 0.0;
    double slow_ghost_max = 0.0, fast_ghost_max = 0.0;
    double slow_bs16_max = 0.0; // error the SAME slow heads would have under BS-INT16
    long tok_errs = 0, slow_checks = 0, fast_checks = 0, ghost_checks = 0;
    int min_slow = 99, max_slow = 0;

    std::vector<float> ssm_before, out_bs16(kOutStride);
    for (int step = 0; step < 64; ++step) {
        const int layer = step % kSpectralAnchorLayers;
        const uint8_t* layer_mask = fx.mask.data() + layer * kH;
        min_slow = std::min(min_slow, layer_slow_count(fx.mask.data(), layer));
        max_slow = std::max(max_slow, layer_slow_count(fx.mask.data(), layer));
        fx.randomize_step(rng, step);
        ssm_before = fx.ssm;

        // --- 1. Commit + delta-log + pre-state + m0 pass (scalar reference, slow-head aware).
        std::fill(fx.out.begin(), fx.out.end(), 0.0f);
        Status st = f2_wy_bs_int16_delta_slowmask_ref(
            fx.q.data(), fx.k.data(), fx.v.data(), fx.g.data(), fx.beta.data(),
            fx.ssm.data(), kSlotIds, kSsmStride, fx.draft_idx, kMaxDrafts, fx.d_dv.data(), fx.out.data(),
            kB, kC, layer_mask,
            /*ro_ghost=*/false, fx.pre_ssm.data(), kSsmStride, fx.m0_dv.data(), kB);
        assert(st == Status::Ok);
        // Exact FP32 pre-state snapshot, bit-for-bit (slow heads included).
        assert(std::memcmp(fx.pre_ssm.data(), ssm_before.data(), ssm_before.size() * sizeof(float)) == 0);

        // --- Oracle (pure FP32, double accumulation) from the same pre-state.
        std::fill(fx.out_oracle.begin(), fx.out_oracle.end(), 0.0f);
        st = f2_wy_pure_fp32_oracle(
            fx.q.data(), fx.k.data(), fx.v.data(), fx.g.data(), fx.beta.data(),
            ssm_before.data(), fx.ssm_oracle.data(), kSlotIds, kSsmStride, fx.draft_idx,
            fx.out_oracle.data(), kB, kC);
        assert(st == Status::Ok);
        HeadErr oe = classify_err(fx.out.data(), fx.out_oracle.data(), layer_mask);
        slow_commit_max = std::max(slow_commit_max, oe.slow_max);
        fast_commit_max = std::max(fast_commit_max, oe.fast_max);
        slow_checks += oe.slow_n;
        fast_checks += oe.fast_n;
        for (long i = 0; i < static_cast<long>(kOutStride); ++i) {
            const int h = static_cast<int>((i / kDV) % kH);
            const double err = std::fabs(static_cast<double>(fx.out[i]) - static_cast<double>(fx.out_oracle[i]));
            if (err > ((layer_mask[h] != 0) ? 1e-6 : 1.5e-4)) ++tok_errs;
        }
        // Committed state vs oracle state (slow heads must stay FP32-exact to <= 1e-6).
        {
            double s_max = 0.0, f_max = 0.0;
            for (int s = 0; s < kMaxSlots; ++s) {
                if (std::find(kSlotIds, kSlotIds + kB, s) == kSlotIds + kB) continue;
                for (int h = 0; h < kH; ++h) {
                    const bool slow = layer_mask[h] != 0;
                    const float* a = fx.ssm.data() + s * kSsmStride + h * kDV * kDK;
                    const float* b = fx.ssm_oracle.data() + s * kSsmStride + h * kDV * kDK;
                    for (int i = 0; i < kDV * kDK; ++i) {
                        const double err = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
                        if (slow) s_max = std::max(s_max, err); else f_max = std::max(f_max, err);
                    }
                }
            }
            slow_state_max = std::max(slow_state_max, s_max);
            fast_state_max = std::max(fast_state_max, f_max);
        }

        // --- Counterfactual: force the SAME step through the all-fast BS-INT16 path (W151-B
        //     reference) to quantify what the slow heads would lose without the FP32 path.
        {
            std::vector<float> ssm_bs16 = ssm_before;
            std::vector<float> ddv_scratch(kMaxDrafts * kVDim, 0.0f);
            std::fill(out_bs16.begin(), out_bs16.end(), 0.0f);
            st = w151b::f2_wy_bs_int16_delta_ghost_slot_ref(
                fx.q.data(), fx.k.data(), fx.v.data(), fx.g.data(), fx.beta.data(),
                ssm_bs16.data(), kSlotIds, kSsmStride, fx.draft_idx, kMaxDrafts, ddv_scratch.data(), out_bs16.data(),
                kB, kC, /*ro_ghost=*/false, nullptr, 0, nullptr, 0);
            assert(st == Status::Ok);
            for (int m = 0; m < kM; ++m) {
                for (int h = 0; h < kH; ++h) {
                    if (layer_mask[h] == 0) continue;
                    for (int r = 0; r < kDV; ++r) {
                        const size_t i = (static_cast<size_t>(m) * kH + h) * kDV + r;
                        slow_bs16_max = std::max(slow_bs16_max,
                            std::fabs(static_cast<double>(out_bs16[i]) - static_cast<double>(fx.out_oracle[i])));
                    }
                }
            }
            // Fast heads: slowmask-aware reference == W151-B reference bit-for-bit (same codec, same math).
            for (int m = 0; m < kM; ++m) {
                for (int h = 0; h < kH; ++h) {
                    if (layer_mask[h] != 0) continue;
                    for (int r = 0; r < kDV; ++r) {
                        const size_t i = (static_cast<size_t>(m) * kH + h) * kDV + r;
                        assert(std::memcmp(&fx.out[i], &out_bs16[i], sizeof(float)) == 0);
                    }
                }
            }
        }

        // --- 2. True read-only ghost pass reading pre_ssm (frozen pre-state): 0 byte mutation.
        const auto ssm_snap = fx.ssm;
        const auto pre_ssm_snap = fx.pre_ssm;
        const auto d_dv_snap = fx.d_dv;
        const auto m0_dv_snap = fx.m0_dv;
        std::fill(fx.out.begin(), fx.out.end(), 0.0f);
        st = f2_wy_bs_int16_delta_slowmask_ref(
            fx.q.data(), fx.k.data(), fx.v.data(), fx.g.data(), fx.beta.data(),
            fx.pre_ssm.data(), kSlotIds, kSsmStride, fx.draft_idx, kMaxDrafts, fx.d_dv.data(), fx.out.data(),
            kB, kC, layer_mask,
            /*ro_ghost=*/true, fx.pre_ssm.data(), kSsmStride, fx.m0_dv.data(), kB);
        assert(st == Status::Ok);
        assert(std::memcmp(fx.ssm.data(), ssm_snap.data(), ssm_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(fx.pre_ssm.data(), pre_ssm_snap.data(), pre_ssm_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(fx.d_dv.data(), d_dv_snap.data(), d_dv_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(fx.m0_dv.data(), m0_dv_snap.data(), m0_dv_snap.size() * sizeof(float)) == 0);

        // Ghost readouts for ALL rows vs independent FP32 forward Householder recurrence.
        std::vector<float> ghost_ref(kDV);
        for (int b = 0; b < kB; ++b) {
            const int slot = kSlotIds[b];
            for (int t = 0; t < kC; ++t) {
                const int m = b * kC + t;
                for (int h = 0; h < kH; ++h) {
                    const float* s0 = fx.pre_ssm.data() + slot * kSsmStride + h * kDV * kDK;
                    const float* qt = fx.q.data() + (static_cast<size_t>(m) * kH + h) * kDK;
                    const float* kt = fx.k.data() + (static_cast<size_t>(m) * kH + h) * kR * kDK;
                    const float* vt = fx.v.data() + (static_cast<size_t>(m) * kH + h) * kR * kDV;
                    const float gt = fx.g[static_cast<size_t>(m) * kH + h];
                    const float* bt = fx.beta.data() + (static_cast<size_t>(m) * kH + h) * kR;
                    single_tok_forward_householder_fp32(s0, qt, kt, vt, gt, bt, ghost_ref.data(), kDK, kDV, kR);
                    const bool slow = layer_mask[h] != 0;
                    for (int r = 0; r < kDV; ++r) {
                        const float got = fx.out[(static_cast<size_t>(m) * kH + h) * kDV + r];
                        const double err = std::fabs(static_cast<double>(got) - static_cast<double>(ghost_ref[r]));
                        if (slow) { slow_ghost_max = std::max(slow_ghost_max, err); assert(err <= 1e-6); }
                        else       { fast_ghost_max = std::max(fast_ghost_max, err); assert(err <= 1.5e-4); }
                        ++ghost_checks;
                    }
                }
            }
        }
        assert(oe.slow_max <= 1e-6);
        assert(oe.fast_max <= 1.5e-4);
    }
    assert(tok_errs == 0);
    assert(slow_checks > 0 && fast_checks > 0 && ghost_checks == static_cast<long>(64 * kOutStride));
    assert(min_slow == 12 && max_slow == 21);
    std::printf("[PASS] test_f2_64step_b4_m12_commit_rollback_ro_ghost_shipped_mask\n"
                "       layers=32 (slow heads/layer %d..%d) tok_errs=%ld/%ld  commit: slow_max=%.3e fast_max=%.3e\n"
                "       state: slow_max=%.3e fast_max=%.3e  ghost(all rows, 0 B mutated): slow_max=%.3e fast_max=%.3e\n"
                "       same slow heads under BS-INT16 would err %.3e (FP32 path is necessary for <= 1e-6)\n",
                min_slow, max_slow, tok_errs, static_cast<long>(64 * kOutStride),
                slow_commit_max, fast_commit_max, slow_state_max, fast_state_max, slow_ghost_max, fast_ghost_max,
                slow_bs16_max);
}

// ---------------------------------------------------------------------------
// 3. Real kernel body on CPU lanes: masked vs unmasked bit-identity for fast heads
// ---------------------------------------------------------------------------
// Grid dim3(H, B) executed CTA-by-CTA on 256 CPU lanes. `seed_base > 0` pins the random
// per-lane scheduler seed per CTA so that two runs of the SAME (b, h) with identical control flow
// (e.g. fast head, mask vs nullptr) see identical interleavings: any output difference is then
// attributable to the code path alone. Different (b, h) still get different interleavings.
template <bool RO_GHOST>
void run_wy_body_all_ctas(const float* q, const float* k, const float* v, const float* g, const float* beta,
                          float* ssm, const int32_t* slots, size_t stride, const int32_t* draft, int max_drafts,
                          float* ddv, float* out, float* pre, size_t pre_stride, float* m0, int m0n,
                          const uint8_t* mask, int B, int C, int H, uint64_t seed_base = 0) {
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            if (seed_base != 0) lanes::g.rng = seed_base + static_cast<uint64_t>(b) * 1000003ULL + static_cast<uint64_t>(h);
            lanes::run(256, lanes::Dim{h, b, 0}, [&] {
                f2_wy_bs_int16_delta_slot_body<RO_GHOST>(
                    q, k, v, g, beta, ssm, slots, stride, draft, max_drafts, ddv, out, pre, pre_stride,
                    m0, m0n, mask, B, C, H);
            });
        }
    }
}

void test_f2_kernel_body_lanes_slowmask_bitidentity() {
    for (int layer : {3, 19}) { // 13 and 21 slow heads
        F2Fixture fx(0x152A0000ULL + static_cast<uint64_t>(layer));
        SplitMix64 rng(0x152A1A7E0ULL + static_cast<uint64_t>(layer));
        fx.randomize_step(rng, layer);
        const uint8_t* layer_mask = fx.mask.data() + layer * kH;
        const auto ssm0 = fx.ssm;

        // A: masked run (slow heads -> FP32 path). B: nullptr mask (all fast). Same inputs/state.
        struct RunOut {
            std::vector<float> ssm, out, ddv, m0, pre;
            RunOut(const F2Fixture& f)
                : ssm(f.ssm), out(kOutStride, 0.0f), ddv(kMaxDrafts * kVDim, 0.0f), m0(kB * kVDim, 0.0f),
                  pre(kMaxSlots * kSsmStride, -999.0f) {}
        };
        RunOut A(fx), B(fx);
        run_wy_body_all_ctas<false>(fx.q.data(), fx.k.data(), fx.v.data(), fx.g.data(), fx.beta.data(),
            A.ssm.data(), kSlotIds, kSsmStride, fx.draft_idx, kMaxDrafts, A.ddv.data(), A.out.data(),
            A.pre.data(), kSsmStride, A.m0.data(), kB, layer_mask, kB, kC, kH, 0x5EED0001ULL + 7ULL * static_cast<uint64_t>(layer));
        run_wy_body_all_ctas<false>(fx.q.data(), fx.k.data(), fx.v.data(), fx.g.data(), fx.beta.data(),
            B.ssm.data(), kSlotIds, kSsmStride, fx.draft_idx, kMaxDrafts, B.ddv.data(), B.out.data(),
            B.pre.data(), kSsmStride, B.m0.data(), kB, nullptr, kB, kC, kH, 0x5EED0001ULL + 7ULL * static_cast<uint64_t>(layer));
        // pre-state snapshot is exact FP32 in both runs.
        assert(std::memcmp(A.pre.data(), ssm0.data(), ssm0.size() * sizeof(float)) == 0);
        assert(std::memcmp(B.pre.data(), ssm0.data(), ssm0.size() * sizeof(float)) == 0);

        // Scalar slowmask-aware reference + oracle on the same inputs.
        RunOut R(fx);
        std::fill(R.out.begin(), R.out.end(), 0.0f);
        Status st = f2_wy_bs_int16_delta_slowmask_ref(
            fx.q.data(), fx.k.data(), fx.v.data(), fx.g.data(), fx.beta.data(),
            R.ssm.data(), kSlotIds, kSsmStride, fx.draft_idx, kMaxDrafts, R.ddv.data(), R.out.data(),
            kB, kC, layer_mask, false, R.pre.data(), kSsmStride, R.m0.data(), kB);
        assert(st == Status::Ok);
        std::vector<float> ssm_oracle(kMaxSlots * kSsmStride), out_oracle(kOutStride, 0.0f);
        st = f2_wy_pure_fp32_oracle(fx.q.data(), fx.k.data(), fx.v.data(), fx.g.data(), fx.beta.data(),
            ssm0.data(), ssm_oracle.data(), kSlotIds, kSsmStride, fx.draft_idx, out_oracle.data(), kB, kC);
        assert(st == Status::Ok);

        double k_fast_vs_ref = 0.0, k_slow_vs_ref = 0.0, k_slow_vs_oracle = 0.0, k_fast_vs_oracle = 0.0;
        double s_fast_vs_ref = 0.0, s_slow_vs_ref = 0.0, s_slow_vs_oracle = 0.0;
        for (int m = 0; m < kM; ++m) {
            for (int h = 0; h < kH; ++h) {
                const bool slow = layer_mask[h] != 0;
                for (int r = 0; r < kDV; ++r) {
                    const size_t i = (static_cast<size_t>(m) * kH + h) * kDV + r;
                    const double kr = std::fabs(static_cast<double>(A.out[i]) - R.out[i]);
                    const double ko = std::fabs(static_cast<double>(A.out[i]) - out_oracle[i]);
                    if (slow) { k_slow_vs_ref = std::max(k_slow_vs_ref, kr); k_slow_vs_oracle = std::max(k_slow_vs_oracle, ko); }
                    else       { k_fast_vs_ref = std::max(k_fast_vs_ref, kr); k_fast_vs_oracle = std::max(k_fast_vs_oracle, ko); }
                    if (!slow) {
                        // FAST HEADS: masked run == unmasked run, bit-for-bit (identical BS-INT16 LDS path).
                        assert(std::memcmp(&A.out[i], &B.out[i], sizeof(float)) == 0);
                    }
                }
            }
        }
        for (int b = 0; b < kB; ++b) {
            const int slot = kSlotIds[b];
            for (int h = 0; h < kH; ++h) {
                const bool slow = layer_mask[h] != 0;
                const float* ka = A.ssm.data() + slot * kSsmStride + h * kDV * kDK;
                const float* kb = B.ssm.data() + slot * kSsmStride + h * kDV * kDK;
                const float* kr = R.ssm.data() + slot * kSsmStride + h * kDV * kDK;
                const float* ko = ssm_oracle.data() + slot * kSsmStride + h * kDV * kDK;
                for (int i = 0; i < kDV * kDK; ++i) {
                    const double er = std::fabs(static_cast<double>(ka[i]) - kr[i]);
                    const double eo = std::fabs(static_cast<double>(ka[i]) - ko[i]);
                    if (slow) { s_slow_vs_ref = std::max(s_slow_vs_ref, er); s_slow_vs_oracle = std::max(s_slow_vs_oracle, eo); }
                    else       { s_fast_vs_ref = std::max(s_fast_vs_ref, er);
                                 assert(std::memcmp(&ka[i], &kb[i], sizeof(float)) == 0); }
                }
                // delta_dv / m0_dv for fast heads: bit-identical between masked and unmasked runs.
                for (int d = 0; d < kMaxDrafts; ++d) {
                    for (int u = 0; u < kR; ++u) {
                        for (int r = 0; r < kDV; ++r) {
                            const size_t off = ((static_cast<size_t>(d) * kH + h) * kR + u) * kDV + r;
                            if (!slow) assert(A.ddv[off] == B.ddv[off]);
                        }
                    }
                }
                for (int u = 0; u < kR; ++u) {
                    for (int r = 0; r < kDV; ++r) {
                        const size_t off = ((static_cast<size_t>(b) * kH + h) * kR + u) * kDV + r;
                        if (!slow) assert(A.m0[off] == B.m0[off]);
                    }
                }
            }
        }
        assert(k_slow_vs_oracle <= 1e-6 && k_slow_vs_ref <= 1e-6);
        assert(k_fast_vs_oracle <= 1.5e-4 && k_fast_vs_ref <= 1.5e-4);
        assert(s_slow_vs_oracle <= 1e-6 && s_slow_vs_ref <= 1e-6);

        // Ghost body (RO_GHOST=true): 0 byte mutation, fast heads bit-identical, slow heads <= 1e-6 vs oracle ghost.
        RunOut GA(fx), GB(fx);
        GA.ssm = ssm0; GB.ssm = ssm0;
        const auto ssm_snap = GA.ssm;
        run_wy_body_all_ctas<true>(fx.q.data(), fx.k.data(), fx.v.data(), fx.g.data(), fx.beta.data(),
            GA.ssm.data(), kSlotIds, kSsmStride, nullptr, 0, nullptr, GA.out.data(), nullptr, 0, nullptr, 0,
            layer_mask, kB, kC, kH, 0x5EED1001ULL + 7ULL * static_cast<uint64_t>(layer));
        run_wy_body_all_ctas<true>(fx.q.data(), fx.k.data(), fx.v.data(), fx.g.data(), fx.beta.data(),
            GB.ssm.data(), kSlotIds, kSsmStride, nullptr, 0, nullptr, GB.out.data(), nullptr, 0, nullptr, 0,
            nullptr, kB, kC, kH, 0x5EED1001ULL + 7ULL * static_cast<uint64_t>(layer));
        assert(std::memcmp(GA.ssm.data(), ssm_snap.data(), ssm_snap.size() * sizeof(float)) == 0);
        assert(std::memcmp(GB.ssm.data(), ssm_snap.data(), ssm_snap.size() * sizeof(float)) == 0);
        std::vector<float> ghost_ref(kDV);
        double g_slow = 0.0, g_fast = 0.0;
        for (int b = 0; b < kB; ++b) {
            const int slot = kSlotIds[b];
            for (int t = 0; t < kC; ++t) {
                const int m = b * kC + t;
                for (int h = 0; h < kH; ++h) {
                    const bool slow = layer_mask[h] != 0;
                    single_tok_forward_householder_fp32(
                        ssm0.data() + slot * kSsmStride + h * kDV * kDK,
                        fx.q.data() + (static_cast<size_t>(m) * kH + h) * kDK,
                        fx.k.data() + (static_cast<size_t>(m) * kH + h) * kR * kDK,
                        fx.v.data() + (static_cast<size_t>(m) * kH + h) * kR * kDV,
                        fx.g[static_cast<size_t>(m) * kH + h],
                        fx.beta.data() + (static_cast<size_t>(m) * kH + h) * kR,
                        ghost_ref.data(), kDK, kDV, kR);
                    for (int r = 0; r < kDV; ++r) {
                        const size_t i = (static_cast<size_t>(m) * kH + h) * kDV + r;
                        const double err = std::fabs(static_cast<double>(GA.out[i]) - ghost_ref[r]);
                        if (slow) g_slow = std::max(g_slow, err); else g_fast = std::max(g_fast, err);
                        if (!slow) assert(std::memcmp(&GA.out[i], &GB.out[i], sizeof(float)) == 0);
                    }
                }
            }
        }
        assert(g_slow <= 1e-6 && g_fast <= 1.5e-4);
        std::printf("[PASS] test_f2_kernel_body_lanes_slowmask_bitidentity layer=%d (%d slow heads)\n"
                    "       REAL body vs oracle: out slow=%.3e fast=%.3e | state slow=%.3e | ghost slow=%.3e fast=%.3e\n"
                    "       REAL body vs scalar ref: out slow=%.3e fast=%.3e | state slow=%.3e fast=%.3e\n"
                    "       fast heads (mask==0): out/state/delta_dv/m0_dv/ghost BIT-IDENTICAL masked vs unmasked\n",
                    layer, layer_slow_count(fx.mask.data(), layer),
                    k_slow_vs_oracle, k_fast_vs_oracle, s_slow_vs_oracle, g_slow, g_fast,
                    k_slow_vs_ref, k_fast_vs_ref, s_slow_vs_ref, s_fast_vs_ref);
    }
}

// ---------------------------------------------------------------------------
// 4. F3 WideRes FP24 + decensor (B=4 M=12 H=3072 R=3)
// ---------------------------------------------------------------------------
constexpr int    kF3M = 12, kF3H = kWideResTailH, kF3R = kWideResTailStreams;
constexpr size_t kF3PlaneElems = static_cast<size_t>(kF3M) * kF3R * kF3H;
constexpr size_t kF3RowElems = static_cast<size_t>(kF3M) * kF3H;
constexpr float  kF3Eps = 1e-6f;
constexpr float  kF3MaxForget = 0.5f;

// Heap buffer with canaries on both sides: proves 0 OOB together with ASan.
template <typename T>
struct Guarded {
    static constexpr size_t kPad = 64;
    std::vector<T> mem;
    size_t n = 0;
    T canary{};
    Guarded(size_t elems, T canary_) : mem(elems + 2 * kPad, canary_), n(elems), canary(canary_) {}
    T* data() { return mem.data() + kPad; }
    const T* data() const { return mem.data() + kPad; }
    bool intact() const {
        for (size_t i = 0; i < kPad; ++i) {
            if (mem[i] != canary || mem[kPad + n + i] != canary) return false;
        }
        return true;
    }
};

// Standalone legacy kernels (verbatim per-lane arithmetic of nemochonk_kernels.cu /
// nemochonk_decensor.cu, same as tests/test_w74_v4_tail_cpu.cpp), lane-based.
void legacy_wr_write(uint16_t* hi, uint8_t* lo, const float* upd, const float* extra, const float* wl,
                     const float* retl, float max_forget, int M) {
    constexpr int H = kF3H, R = kF3R;
    for (int m = 0; m < M; ++m) {
        lanes::run(256, lanes::Dim{m, 0, 0}, [&] {
            const int tid = threadIdx.x;
            float sw[3], sret[3];
            for (int s = 0; s < R; ++s) {
                sw[s] = 2.0f * w74_fused::sigmoid_safe(wl[s]);
                sret[s] = 1.0f - max_forget * w74_fused::sigmoid_neg_safe(retl[s]);
            }
            const size_t tok = size_t(m) * H;
            const size_t base = size_t(m) * R * H;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 u = upd ? *reinterpret_cast<const float4*>(upd + tok + d4) : make_float4(0, 0, 0, 0);
                if (extra) {
                    const float4 eu = *reinterpret_cast<const float4*>(extra + tok + d4);
                    u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
                }
                for (int s = 0; s < R; ++s) {
                    const size_t off = base + size_t(s) * H + d4;
                    const float4 ov = w74_fused::load4(hi + off, lo + off);
                    const float4 nv = make_float4(
                        fmaf(ov.x, sret[s], u.x * sw[s]), fmaf(ov.y, sret[s], u.y * sw[s]),
                        fmaf(ov.z, sret[s], u.z * sw[s]), fmaf(ov.w, sret[s], u.w * sw[s]));
                    (void)w74_fused::pack_store_unpack4(hi + off, lo + off, nv);
                }
            }
            __syncthreads();
        });
    }
}

void legacy_decensor_fp24(uint16_t* hi, uint8_t* lo, const float* dirs, const float* taus, const float* lw,
                          const float* ms, int mode_stride, int M, int K, float tscale) {
    constexpr int H = kF3H, R = kF3R;
    constexpr float kInvR = 1.0f / float(R);
    for (int m = 0; m < M; ++m) {
        lanes::run(256, lanes::Dim{m, 0, 0}, [&] {
            const float eff = ms[mode_stride ? m : 0] * (*lw);
            if (eff <= 0.0f) return;
            const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
            const size_t base = size_t(m) * R * H;
            float4 buf[3][3];
            float partial[8] = {};
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 h = make_float4(0, 0, 0, 0);
                for (int s = 0; s < R; ++s) {
                    buf[it][s] = w74_fused::load4(hi + base + size_t(s) * H + d4, lo + base + size_t(s) * H + d4);
                    h.x += buf[it][s].x; h.y += buf[it][s].y; h.z += buf[it][s].z; h.w += buf[it][s].w;
                }
                h.x *= kInvR; h.y *= kInvR; h.z *= kInvR; h.w *= kInvR;
                for (int j = 0; j < K; ++j) {
                    const float4 d4v = *reinterpret_cast<const float4*>(dirs + size_t(j) * H + d4);
                    partial[j] += h.x * d4v.x + h.y * d4v.y + h.z * d4v.z + h.w * d4v.w;
                }
            }
            __shared__ float s_warp[8][8];
            __shared__ float s_coeff[8];
            __shared__ int s_any;
            for (int j = 0; j < K; ++j) {
                const float v = w74_fused::warp_reduce_sum(partial[j]);
                if (lane == 0) s_warp[warp][j] = v;
            }
            __syncthreads();
            if (tid == 0) {
                int any = 0;
                for (int j = 0; j < K; ++j) {
                    float p = 0.0f;
                    for (int w = 0; w < 8; ++w) p += s_warp[w][j];
                    const float ex = p - taus[j] * tscale;
                    const float c = (ex > 0.0f) ? (eff * ex) : 0.0f;
                    s_coeff[j] = c;
                    if (c > 0.0f) any = 1;
                }
                s_any = any;
            }
            __syncthreads();
            if (!s_any) return;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 delta = make_float4(0, 0, 0, 0);
                for (int j = 0; j < K; ++j) {
                    const float c = s_coeff[j];
                    if (c > 0.0f) {
                        const float4 d4v = *reinterpret_cast<const float4*>(dirs + size_t(j) * H + d4);
                        delta.x += c * d4v.x; delta.y += c * d4v.y; delta.z += c * d4v.z; delta.w += c * d4v.w;
                    }
                }
                if (delta.x == 0.0f && delta.y == 0.0f && delta.z == 0.0f && delta.w == 0.0f) continue;
                for (int s = 0; s < R; ++s) {
                    const size_t off = base + size_t(s) * H + d4;
                    const float4 sub = make_float4(buf[it][s].x - delta.x, buf[it][s].y - delta.y,
                                                   buf[it][s].z - delta.z, buf[it][s].w - delta.w);
                    (void)w74_fused::pack_store_unpack4(hi + off, lo + off, sub);
                }
            }
        });
    }
}

void legacy_wr_read(const uint16_t* hi, const uint8_t* lo, const float* rl, const float* nw, float* out,
                    int M, float eps) {
    constexpr int H = kF3H, R = kF3R;
    for (int m = 0; m < M; ++m) {
        lanes::run(256, lanes::Dim{m, 0, 0}, [&] {
            const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
            __shared__ float sr[3];
            __shared__ float sred[8];
            if (tid < R) sr[tid] = w74_fused::sigmoid_safe(rl[tid]);
            __syncthreads();
            const size_t base = size_t(m) * R * H;
            float4 mix[3];
            float sq = 0.0f;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 a = make_float4(0, 0, 0, 0);
                for (int s = 0; s < R; ++s) {
                    const float4 sv = w74_fused::load4(hi + base + size_t(s) * H + d4, lo + base + size_t(s) * H + d4);
                    a.x = fmaf(sr[s], sv.x, a.x); a.y = fmaf(sr[s], sv.y, a.y);
                    a.z = fmaf(sr[s], sv.z, a.z); a.w = fmaf(sr[s], sv.w, a.w);
                }
                mix[it] = a;
                sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sq))));
            }
            sq = w74_fused::warp_reduce_sum(sq);
            if (lane == 0) sred[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float tot = w74_fused::warp_reduce_sum(lane < 8 ? sred[lane] : 0.0f);
                if (lane == 0) sred[0] = rsqrtf(tot / float(H) + eps);
            }
            __syncthreads();
            const float inv = sred[0];
            const size_t tok = size_t(m) * H;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                const float4 w = nw ? *reinterpret_cast<const float4*>(nw + d4) : make_float4(1, 1, 1, 1);
                *reinterpret_cast<float4*>(out + tok + d4) = make_float4(
                    mix[it].x * inv * w.x, mix[it].y * inv * w.y, mix[it].z * inv * w.z, mix[it].w * inv * w.w);
            }
        });
    }
}

double max_abs_err(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
}

struct F3Inputs {
    Guarded<float> upd, ext, nw1, dirs, taus, lw, mode_scalar, mode_rows;
    std::vector<float> wl, retl, r1;
    std::vector<uint16_t> init_hi;
    std::vector<uint8_t> init_lo;
    explicit F3Inputs(uint64_t seed)
        : upd(kF3RowElems, -777.f), ext(kF3RowElems, -777.f), nw1(kF3H, -777.f), dirs(4 * kF3H, -777.f),
          taus(4, -777.f), lw(1, -777.f), mode_scalar(1, -777.f), mode_rows(kF3M, -777.f),
          wl(3), retl(3), r1(3), init_hi(kF3PlaneElems), init_lo(kF3PlaneElems) {
        SplitMix64 rng(seed);
        for (size_t i = 0; i < kF3RowElems; ++i) { upd.data()[i] = rng.uniform(-1.0f, 1.0f); ext.data()[i] = rng.uniform(-0.5f, 0.5f); }
        for (size_t i = 0; i < kF3H; ++i) nw1.data()[i] = rng.uniform(0.5f, 1.5f);
        for (size_t i = 0; i < 4 * kF3H; ++i) dirs.data()[i] = rng.uniform(-1.0f, 1.0f) * 0.02f; // ~unit-norm directions
        for (int j = 0; j < 4; ++j) taus.data()[j] = -0.5f; // decensor FIRES (excess > 0) for active rows
        lw.data()[0] = 1.0f;
        mode_scalar.data()[0] = 1.0f;
        for (int m = 0; m < kF3M; ++m) mode_rows.data()[m] = (m % 3 == 2) ? 0.0f : 1.0f; // per-row gating
        for (int s = 0; s < 3; ++s) { wl[s] = rng.uniform(-1.0f, 1.0f); retl[s] = rng.uniform(-1.0f, 1.0f); r1[s] = rng.uniform(-1.0f, 1.0f); }
        for (size_t i = 0; i < kF3PlaneElems; ++i) {
            const float x = rng.uniform(-2.0f, 2.0f);
            uint16_t h; uint8_t l;
            w150a::fp32_to_fp24_rne_ref(x, h, l);
            init_hi[i] = h; init_lo[i] = l;
        }
    }
};

template <bool HAS_OUT1>
void run_my_decensor_rows(uint16_t* hi, uint8_t* lo, const F3Inputs& in, const float* mode_s, int K, int mode_stride,
                          float* out1, float* sum_sq, float* inv_rms) {
    for (int m = 0; m < kF3M; ++m) {
        lanes::run(256, lanes::Dim{m, 0, 0}, [&] {
            f3_wideres_fp24_decensor_row<HAS_OUT1>(
                hi, lo, in.upd.data(), in.ext.data(), in.wl.data(), in.retl.data(), kF3MaxForget,
                in.dirs.data(), in.taus.data(), in.lw.data(), mode_s, K, 1.0f,
                in.r1.data(), in.nw1.data(), out1, sum_sq, inv_rms, m, kF3Eps, mode_stride);
        });
    }
}

template <bool HAS_OUT1, bool HAS_OUT2>
void run_w74_rows(uint16_t* hi, uint8_t* lo, const F3Inputs& in, const float* mode_s, int K, int mode_stride, float* out1) {
    for (int m = 0; m < kF3M; ++m) {
        lanes::run(256, lanes::Dim{m, 0, 0}, [&] {
            w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<HAS_OUT1, HAS_OUT2, 4>(
                hi, lo, in.upd.data(), in.ext.data(), in.wl.data(), in.retl.data(), kF3MaxForget,
                in.dirs.data(), in.taus.data(), in.lw.data(), mode_s, K, 1.0f,
                in.r1.data(), in.nw1.data(), out1, nullptr, nullptr, nullptr, m, kF3Eps, mode_stride);
        });
    }
}

void test_f3_wideres_fp24_decensor_b4_m12() {
    using hf::nemochonk::w150a::fp24_to_fp32_ref;
    double worst_scalar = 0.0, worst_legacy = 0.0, worst_telemetry = 0.0, worst_f3_vs_fallback = 0.0, worst_planes_scalar = 0.0;
    int cfgs = 0;
    double min_differing_frac = 1.0;
    for (int mode_stride : {0, 1}) {
        for (int K : {1, 3, 4}) {
            ++cfgs;
            F3Inputs in(0x152AF300ULL + static_cast<uint64_t>(mode_stride * 10 + K));
            const float* mode_s = mode_stride ? in.mode_rows.data() : in.mode_scalar.data();
            Guarded<uint16_t> hi_A(kF3PlaneElems, 0xBEEF), hi_W(kF3PlaneElems, 0xBEEF), hi_L(kF3PlaneElems, 0xBEEF),
                                hi_S(kF3PlaneElems, 0xBEEF), hi_N(kF3PlaneElems, 0xBEEF), hi_F(kF3PlaneElems, 0xBEEF), hi_B(kF3PlaneElems, 0xBEEF);
            Guarded<uint8_t> lo_A(kF3PlaneElems, 0xA5), lo_W(kF3PlaneElems, 0xA5), lo_L(kF3PlaneElems, 0xA5),
                               lo_S(kF3PlaneElems, 0xA5), lo_N(kF3PlaneElems, 0xA5), lo_F(kF3PlaneElems, 0xA5), lo_B(kF3PlaneElems, 0xA5);
            {
                using PlanePair = std::pair<Guarded<uint16_t>*, Guarded<uint8_t>*>;
                const std::vector<PlanePair> planes = {
                    std::make_pair(&hi_A, &lo_A), std::make_pair(&hi_W, &lo_W), std::make_pair(&hi_L, &lo_L),
                    std::make_pair(&hi_S, &lo_S), std::make_pair(&hi_N, &lo_N), std::make_pair(&hi_F, &lo_F),
                    std::make_pair(&hi_B, &lo_B)};
                for (const PlanePair& pl : planes) {
                    std::memcpy(pl.first->data(), in.init_hi.data(), in.init_hi.size() * sizeof(uint16_t));
                    std::memcpy(pl.second->data(), in.init_lo.data(), in.init_lo.size() * sizeof(uint8_t));
                }
            }
            Guarded<float> out_A(kF3RowElems, -1.f), out_W(kF3RowElems, -1.f), out_L(kF3RowElems, -1.f),
                               out_S(kF3RowElems, -1.f), out_F(kF3RowElems, -1.f), out_B(kF3RowElems, -1.f);
            Guarded<float> sq_A(kF3M, -1.f), inv_A(kF3M, -1.f), sq_S(kF3M, -1.f), inv_S(kF3M, -1.f), sq_F(kF3M, -1.f), inv_F(kF3M, -1.f);

            // A: W152-A decensor-fused row (real device body). W: live W74 Track-4A row.
            run_my_decensor_rows<true>(hi_A.data(), lo_A.data(), in, mode_s, K, mode_stride, out_A.data(), sq_A.data(), inv_A.data());
            run_w74_rows<true, false>(hi_W.data(), lo_W.data(), in, mode_s, K, mode_stride, out_W.data());
            assert(std::memcmp(hi_A.data(), hi_W.data(), kF3PlaneElems * sizeof(uint16_t)) == 0);
            assert(std::memcmp(lo_A.data(), lo_W.data(), kF3PlaneElems * sizeof(uint8_t)) == 0);
            assert(std::memcmp(out_A.data(), out_W.data(), kF3RowElems * sizeof(float)) == 0); // 0 ULP
            // HAS_OUT1=false twin (write + decensor, no read) vs W74 <false,false,4>: planes 0 ULP.
            {
                Guarded<uint16_t> hi_A0(kF3PlaneElems, 0xBEEF); Guarded<uint8_t> lo_A0(kF3PlaneElems, 0xA5);
                Guarded<uint16_t> hi_W0(kF3PlaneElems, 0xBEEF); Guarded<uint8_t> lo_W0(kF3PlaneElems, 0xA5);
                std::memcpy(hi_A0.data(), in.init_hi.data(), in.init_hi.size() * sizeof(uint16_t));
                std::memcpy(lo_A0.data(), in.init_lo.data(), in.init_lo.size() * sizeof(uint8_t));
                std::memcpy(hi_W0.data(), in.init_hi.data(), in.init_hi.size() * sizeof(uint16_t));
                std::memcpy(lo_W0.data(), in.init_lo.data(), in.init_lo.size() * sizeof(uint8_t));
                run_my_decensor_rows<false>(hi_A0.data(), lo_A0.data(), in, mode_s, K, mode_stride, nullptr, nullptr, nullptr);
                run_w74_rows<false, false>(hi_W0.data(), lo_W0.data(), in, mode_s, K, mode_stride, nullptr);
                assert(std::memcmp(hi_A0.data(), hi_W0.data(), kF3PlaneElems * sizeof(uint16_t)) == 0);
                assert(std::memcmp(lo_A0.data(), lo_W0.data(), kF3PlaneElems * sizeof(uint8_t)) == 0);
                assert(hi_A0.intact() && lo_A0.intact() && hi_W0.intact() && lo_W0.intact());
            }

            // L: standalone 3-launch legacy path (write -> decensor_fp24 -> read), lane-based.
            legacy_wr_write(hi_L.data(), lo_L.data(), in.upd.data(), in.ext.data(), in.wl.data(), in.retl.data(), kF3MaxForget, kF3M);
            legacy_decensor_fp24(hi_L.data(), lo_L.data(), in.dirs.data(), in.taus.data(), in.lw.data(), mode_s, mode_stride, kF3M, K, 1.0f);
            legacy_wr_read(hi_L.data(), lo_L.data(), in.r1.data(), in.nw1.data(), out_L.data(), kF3M, kF3Eps);
            worst_legacy = std::max(worst_legacy, max_abs_err(out_A.data(), out_L.data(), kF3RowElems));
            assert(worst_legacy <= 1e-6);

            // S: independent scalar 3-launch reference + F3 telemetry.
            Status st = f3_wideres_fp24_decensor_ref(
                hi_S.data(), lo_S.data(), in.upd.data(), in.ext.data(), in.wl.data(), in.retl.data(), kF3MaxForget,
                in.dirs.data(), in.taus.data(), in.lw.data(), mode_s, K, 1.0f,
                in.r1.data(), in.nw1.data(), out_S.data(), sq_S.data(), inv_S.data(), kF3M, mode_stride);
            assert(st == Status::Ok);
            // Independent reference (double accumulation, different summation order): agreement is bounded by
            // FP24 (E8M15, 15-bit mantissa ~ 6e-5 relative) re-quantization boundaries in the planes, so the
            // tolerance here is the FP24-ulp scale, not 1e-6. The exact-parity proofs are the two lane-exact
            // comparisons above (0 ULP vs the live W74 row, <= 1e-6 vs the standalone legacy kernels).
            worst_scalar = std::max(worst_scalar, max_abs_err(out_A.data(), out_S.data(), kF3RowElems));
            assert(worst_scalar <= 1e-2);
            for (int m = 0; m < kF3M; ++m) {
                const double es = std::fabs(sq_A.data()[m] - sq_S.data()[m]) / std::max(1.0, static_cast<double>(std::fabs(sq_S.data()[m])));
                const double ei = std::fabs(inv_A.data()[m] - inv_S.data()[m]) / std::fabs(inv_S.data()[m]);
                worst_telemetry = std::max({worst_telemetry, es, ei});
            }
            assert(worst_telemetry <= 1e-2);
            // FP24 planes agree with the scalar reference to <= 1e-6 (as FP32 values).
            {
                double pe = 0.0;
                for (size_t i = 0; i < kF3PlaneElems; ++i) {
                    pe = std::max(pe, std::fabs(static_cast<double>(fp24_to_fp32_ref(hi_A.data()[i], lo_A.data()[i])) -
                                                static_cast<double>(fp24_to_fp32_ref(hi_S.data()[i], lo_S.data()[i]))));
                }
                assert(pe <= 1e-2);
                worst_planes_scalar = std::max(worst_planes_scalar, pe);
            }

            // N: decensor DISABLED (mode_s = 0) on the same inputs -> planes MUST differ: decensor not skipped.
            {
                Guarded<float> zero_mode(kF3M, -1.f);
                for (int m = 0; m < kF3M; ++m) zero_mode.data()[m] = 0.0f;
                run_my_decensor_rows<false>(hi_N.data(), lo_N.data(), in, zero_mode.data(), K, mode_stride, nullptr, nullptr, nullptr);
                size_t differing = 0;
                for (size_t i = 0; i < kF3PlaneElems; ++i) differing += (hi_A.data()[i] != hi_N.data()[i] || lo_A.data()[i] != lo_N.data()[i]) ? 1u : 0u;
                assert(differing > 0);
                if (mode_stride == 0) {
                    // all rows active: the decensor subtraction lands on a large fraction of plane
                    // elements (FP24 re-quantization rounds tiny deltas back to the same code, so not all).
                    assert(differing > kF3PlaneElems / 10);
                }
                min_differing_frac = std::min(min_differing_frac, double(differing) / double(kF3PlaneElems));
            }

            // F3 == mixer-side legacy fallback (both decensor-free): live F3 kernel's scalar twin vs
            // the standalone legacy write + read kernels. This is why dec.valid() is NOT a reject there.
            {
                st = w151b::f3_wideres_fp24_full_ref(
                    hi_F.data(), lo_F.data(), in.upd.data(), in.ext.data(), in.wl.data(), in.retl.data(), kF3MaxForget,
                    in.r1.data(), in.nw1.data(), out_F.data(), nullptr, nullptr, nullptr, sq_F.data(), inv_F.data(),
                    kF3M, kF3H, kF3R, kF3Eps, /*read_lim=*/-1);
                assert(st == Status::Ok);
                legacy_wr_write(hi_B.data(), lo_B.data(), in.upd.data(), in.ext.data(), in.wl.data(), in.retl.data(), kF3MaxForget, kF3M);
                legacy_wr_read(hi_B.data(), lo_B.data(), in.r1.data(), in.nw1.data(), out_B.data(), kF3M, kF3Eps);
                // Different RMSNorm reduction order (scalar double sum vs lane tree) -> ~1 ulp of inv_rms.
                worst_f3_vs_fallback = std::max(worst_f3_vs_fallback, max_abs_err(out_F.data(), out_B.data(), kF3RowElems));
                assert(worst_f3_vs_fallback <= 1e-2);
                assert(std::memcmp(hi_F.data(), hi_B.data(), kF3PlaneElems * sizeof(uint16_t)) == 0);
                assert(std::memcmp(lo_F.data(), lo_B.data(), kF3PlaneElems * sizeof(uint8_t)) == 0);
                // And the decensor-fused output is NOT the decensor-free output (so wiring decensor at
                // the decensor-free mixer site would be a semantic change, not a fusion).
                assert(max_abs_err(out_A.data(), out_F.data(), kF3RowElems) > 1e-3);
            }
            assert(hi_A.intact() && lo_A.intact() && hi_W.intact() && lo_W.intact() && hi_L.intact() && lo_L.intact() &&
                   hi_S.intact() && lo_S.intact() && hi_N.intact() && lo_N.intact() && hi_F.intact() && lo_F.intact() && hi_B.intact() && lo_B.intact());
            assert(out_A.intact() && out_W.intact() && out_L.intact() && out_S.intact() && out_F.intact() && out_B.intact());
            assert(sq_A.intact() && inv_A.intact() && sq_S.intact() && inv_S.intact() && sq_F.intact() && inv_F.intact());
            assert(in.upd.intact() && in.ext.intact() && in.nw1.intact() && in.dirs.intact() && in.taus.intact() && in.lw.intact() &&
                   in.mode_scalar.intact() && in.mode_rows.intact());
        }
    }
    std::printf("[PASS] test_f3_wideres_fp24_decensor_b4_m12 (B=4 M=12 H=3072 R=3; K in {1,3,4} x mode_stride in {0,1} = %d cfgs)\n"
                "       W152-A row vs live W74 Track-4A row: planes + out1 0 ULP (bit-identical), <false>/<true,false,4> twins 0 ULP\n"
                "       W152-A row vs 3-launch legacy lanes: max_err=%.3e | vs independent scalar ref (FP24-ulp bounded): out %.3e planes %.3e telemetry rel %.3e\n"
                "       decensor proven NOT skipped (min %.1f%% of plane elements change vs mode_s=0); 0 OOB (all canaries intact + ASan)\n"
                "       F3 kernel twin vs decensor-free mixer-side fallback `wr_write_dual_read`: max_err=%.3e, planes bit-identical\n"
                "       -> dec.valid() is a false reject at that site; decensor-fused output differs from it by > 1e-3 (not a fusion)\n",
                cfgs, worst_legacy, worst_scalar, worst_planes_scalar, worst_telemetry, 100.0 * min_differing_frac, worst_f3_vs_fallback);
}

// ---------------------------------------------------------------------------
// 5. graph_any_order classification
// ---------------------------------------------------------------------------
void test_graph_classification() {
    using namespace hf::any_order;
    const std::vector<Access> no_acc;
    const std::vector<Region> no_moe;
    const char* wy_false =
        "void hf::nemochonk::w150a::w150a_gdp_wy_bs_int16_delta_slot_impl_kernel<false>(float const*, float const*, "
        "float const*, float const*, float const*, float*, int const*, unsigned long, int const*, int, float*, float*, "
        "float*, unsigned long, float*, int, unsigned char const*, int, int, int)";
    const char* wy_true =
        "void hf::nemochonk::w150a::w150a_gdp_wy_bs_int16_delta_slot_impl_kernel<true>(float const*, float const*, "
        "float const*, float const*, float const*, float*, int const*, unsigned long, int const*, int, float*, float*, "
        "float*, unsigned long, float*, int, unsigned char const*, int, int, int)";
    const char* f3_dec =
        "void hf::nemochonk::w152a::w152a_gdp_f3_wideres_fp24_decensor_kernel<true>(unsigned short*, unsigned char*, "
        "float const*, float const*, float const*, float const*, float, float const*, float const*, float const*, "
        "float const*, int, float, float const*, float const*, float*, float*, float*, int, float, int const*, int)";
    for (const char* nm : {wy_false, wy_true, f3_dec}) {
        const Signature s = parse_signature(nm);
        assert(!s.opaque && !s.uses_globals);
        assert(classify_queue_affinity(nm, no_acc, no_moe) == QueueAffinity::Main);
        assert(kernel_basename(nm).find("gdp_") != std::string_view::npos);
        assert(tail_match(nm, s).role == TailRole::None); // never mistaken for a Patch-J tail update/producer
    }
    {
        const Signature s = parse_signature(wy_false);
        assert(s.args.size() == 20 && s.args[16] == Arg::Read && s.args[17] == Arg::Value &&
               s.args[18] == Arg::Value && s.args[19] == Arg::Value);
    }
    {
        const Signature s = parse_signature(f3_dec);
        assert(s.args.size() == 22 && s.args[7] == Arg::Read && s.args[14] == Arg::Read &&
               s.args[15] == Arg::Write && s.args[16] == Arg::Write && s.args[17] == Arg::Write &&
               s.args[21] == Arg::Value);
    }
    std::printf("[PASS] test_graph_classification (3/3 W152-A kernels: Main, non-opaque, 0 unknown, no tail role)\n");
}

// ---------------------------------------------------------------------------
// 6. F3 eligibility
// ---------------------------------------------------------------------------
void test_f3_eligibility() {
    using F3R = F3RejectReason;
    // Mixer-side WR site (live F3): dec.valid() is not an input at all.
    assert(evaluate_f3_wideres_fp24_mixer_wr_eligibility(true, true, 12, 3072, 3, -1, false, true).eligible);
    assert(evaluate_f3_wideres_fp24_mixer_wr_eligibility(true, true, 12, 3072, 3, -1, true, true).reject_reason == F3R::WideResIncompatible);
    assert(evaluate_f3_wideres_fp24_mixer_wr_eligibility(true, false, 12, 3072, 3, -1, false, true).reject_reason == F3R::WideResIncompatible);
    assert(evaluate_f3_wideres_fp24_mixer_wr_eligibility(false, true, 12, 3072, 3, -1, false, true).reject_reason == F3R::FlagOff);
    assert(evaluate_f3_wideres_fp24_mixer_wr_eligibility(true, true, 17, 3072, 3, -1, false, true).reject_reason == F3R::BadShape);
    assert(evaluate_f3_wideres_fp24_mixer_wr_eligibility(true, true, 12, 3072, 3, 13, false, true).reject_reason == F3R::BadShape);
    assert(evaluate_f3_wideres_fp24_mixer_wr_eligibility(true, true, 12, 3072, 3, -1, false, false).reject_reason == F3R::MissingPtrs);
    // Identical to W151-B for every non-decensor input.
    for (bool tiled : {false, true}) for (bool ptrs : {false, true}) for (int M : {12, 17}) for (bool fp24 : {true, false}) {
        const auto a = evaluate_f3_wideres_fp24_mixer_wr_eligibility(true, fp24, M, 3072, 3, -1, tiled, ptrs);
        const auto b = w151b::evaluate_f3_wideres_fp24_full_eligibility(true, fp24, /*has_decensor=*/false, M, 3072, 3, -1, tiled, ptrs);
        assert(a.eligible == b.eligible && a.status == b.status && a.reject_reason == b.reject_reason);
    }
    // Decensor-site (building block): strict W74 geometry + valid decensor view.
    assert(evaluate_f3_wideres_fp24_decensor_eligibility(true, true, 12, 3072, 3, -1, false, true, true, true, 3).eligible);
    assert(evaluate_f3_wideres_fp24_decensor_eligibility(true, true, 12, 3072, 3, -1, false, true, false, true, 3).reject_reason == F3R::MissingPtrs);
    assert(evaluate_f3_wideres_fp24_decensor_eligibility(true, true, 12, 3072, 3, -1, false, true, true, false, 3).reject_reason == F3R::MissingPtrs);
    assert(evaluate_f3_wideres_fp24_decensor_eligibility(true, true, 12, 3072, 3, -1, false, true, true, true, 0).reject_reason == F3R::MissingPtrs);
    assert(evaluate_f3_wideres_fp24_decensor_eligibility(true, true, 12, 3072, 3, -1, false, true, true, true, 5).reject_reason == F3R::MissingPtrs);
    assert(evaluate_f3_wideres_fp24_decensor_eligibility(true, true, 12, 3073, 3, -1, false, true, true, true, 3).reject_reason == F3R::WideResIncompatible);
    assert(evaluate_f3_wideres_fp24_decensor_eligibility(true, true, 12, 3072, 4, -1, false, true, true, true, 3).reject_reason == F3R::WideResIncompatible);
    assert(evaluate_f3_wideres_fp24_decensor_eligibility(true, true, 12, 3072, 3, -1, true, true, true, true, 3).reject_reason == F3R::WideResIncompatible);
    assert(evaluate_f3_wideres_fp24_decensor_eligibility(true, false, 12, 3072, 3, -1, false, true, true, true, 3).reject_reason == F3R::WideResIncompatible);
    std::printf("[PASS] test_f3_eligibility (mixer-site: dec.valid() irrelevant, 16/16 non-decensor inputs identical to W151-B; decensor-site strict)\n");
}

} // namespace

int main() {
    std::printf("=====================================================\n");
    std::printf(" WAVE-152-A CPU TESTS (F2 slow-mask FP32 + F3 decensor) \n");
    std::printf("=====================================================\n");
    test_f2_planner_accepts_slow_mask();
    test_f2_64step_b4_m12_commit_rollback_ro_ghost_shipped_mask();
    test_f2_kernel_body_lanes_slowmask_bitidentity();
    test_f3_wideres_fp24_decensor_b4_m12();
    test_graph_classification();
    test_f3_eligibility();
    std::printf("ALL WAVE-152-A CPU TESTS PASSED!\n");
    return 0;
}
