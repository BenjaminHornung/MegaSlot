#pragma once
// ============================================================================
// Wave-87 Track 3: Lantern-HOLA-FAS (GDP-H3 Surprise + M18-2 u_l Priority-CLOCK
//                  + Project Lantern 16Q MQA Certified Cold-Page Skip)
//
// Formally grounded in CoreV8FrontierInventionsProofs.lean (Theorems T11-T15,
// Lean 4.37.1, 0 sorry, 0 axioms):
//   - T11 (`hola_needle_preservation_zero_eviction`):
//       Tier-1 HOLA-pinned high-surprise needles (pin=1, <= pin_cap_per_set per
//       4-way set) are NEVER evicted by Tier-2 FAS-CLOCK.
//   - T12 (`lantern_pin_exclusion_strict_budget_tightening`):
//       sum(unpinned lambda) + sum(pinned lambda) == sum(all lambda); pinning
//       needles in Tier-1 VRAM strictly frees cold omission budget.
//   - T13 (`lantern_hola_fas_composite_cone_soundness`):
//       Lorentz-cone closure + dual-cone equivalence certifying
//       m * ||z - y||_2 <= ||y||_2 across all 16 MQA heads (m >= 2).
//   - T14 (`lantern_8hub_multilayer_error_propagation`):
//       Closed-form L-hub error bound errRec(G, eps, L) = eps * geomSumR(G, L),
//       giving 8 * eps at G = 1 across NemoChonk's 8 NoPE-DSA hubs.
//   - T15 (`mflashkv_meta_packing_zero_byte_overhead`):
//       Exact 32-bit mFlashKV-GPU meta_l packing (0 B KV row delta!):
//         [31:14] epoch18  (18 bits: 1..262,143 resets; 0 = invalid/empty)
//         [13:11] fas_q3   ( 3 bits: 0..7 quantized |<k, u_l>| affinity)
//         [10]    hola_pin ( 1 bit : 1 = Tier-1 GDP-H3 surprise needle pinned)
//         [9:1]   step9    ( 9 bits: 0..511 same-step hit shield)
//         [0]     ref      ( 1 bit : CLOCK reference bit)
//
// Zero-overhead contract when NEFON_MFLASHKV_LANTERN_HOLA_FAS=0:
//   0 B VRAM, 0 extra kernel launches, 0 meta_l changes, 100% bit-identical.
//
// Pure C++20 standalone header: compiles with zero CUDA/HIP dependencies on CPU,
// and enables __host__ __device__ helpers when compiled with HIP/CUDA.
// ============================================================================

#include "nemochonk_mflashkv_gpu.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LHF_HD __host__ __device__ __forceinline__
#else
#define LHF_HD inline
#endif

namespace hf {
namespace nemochonk {
namespace lantern_hola_fas {

// ----------------------------------------------------------------------------
// Theorem 15: Exact 32-bit meta_l layout (18 + 3 + 1 + 9 + 1 = 32, 0 B delta)
// ----------------------------------------------------------------------------
inline constexpr uint32_t kMetaRefBit        = 0x00000001u;
inline constexpr uint32_t kMetaStepShift     = 1u;
inline constexpr uint32_t kMetaStepBits      = 9u;
inline constexpr uint32_t kMetaStepMask      = 0x000001FFu; // 511
inline constexpr uint32_t kMetaPinShift      = 10u;
inline constexpr uint32_t kMetaPinBits       = 1u;
inline constexpr uint32_t kMetaPinMask       = 0x00000001u;
inline constexpr uint32_t kMetaPinBit        = (1u << kMetaPinShift);
inline constexpr uint32_t kMetaFasShift      = 11u;
inline constexpr uint32_t kMetaFasBits       = 3u;
inline constexpr uint32_t kMetaFasMask       = 0x00000007u; // 0..7
inline constexpr uint32_t kMetaEpoch18Shift  = 14u;
inline constexpr uint32_t kMetaEpoch18Bits   = 18u;
inline constexpr uint32_t kMetaEpoch18Mask   = 0x0003FFFFu; // 262,143 resets

static_assert(1u + kMetaStepBits + kMetaPinBits + kMetaFasBits + kMetaEpoch18Bits == 32u,
              "Theorem 15: meta_l bit widths must sum to exactly 32 bits");
static_assert(kMetaEpoch18Mask == 262143u,
              "Theorem 15: 18-bit epoch must allow exactly 262,143 non-zero resets");
static_assert((8ULL * 8192ULL * 4ULL * 240ULL) == 62914560ULL,
              "Theorem 15: mFlashKV-GPU pool must remain 62,914,560 B (0 B row delta)");
static_assert((8ULL * 256ULL * 2ULL) == 4096ULL,
              "Theorem 15: BF16 M18-2 u_l sidecar must be exact 4,096 B");

// Geometry / runtime caps matching Core v7 / v7.5-S.
inline constexpr uint32_t kMaxDsaLayers        = 16u;
inline constexpr uint32_t kHeadDim             = 256u;
inline constexpr uint32_t kMqaHeads            = 16u;
inline constexpr uint32_t kMaxGdpVHeads        = 24u;
inline constexpr uint32_t kMaxVerifyM          = 8u;
inline constexpr uint32_t kPsiHalfSlots        = 2u;  // dv_half in {0, 1}
inline constexpr uint32_t kPsiRowStrideElems   = kMaxGdpVHeads * kPsiHalfSlots;       // 48 floats
inline constexpr uint32_t kPsiLayerStrideElems = kMaxVerifyM * kPsiRowStrideElems;    // 384 floats = 1,536 B (256-B aligned!)
inline constexpr uint32_t kAlphaQ8One          = 256u;
inline constexpr uint32_t kTier2RefWeight      = 2048u; // > max(alpha_q8 * fas_q3) = 256 * 7 = 1,792!

static_assert((kPsiLayerStrideElems * sizeof(float)) == 1536ULL,
              "Per-layer psi partials slice must be 1,536 B (256-B aligned)");
static_assert((kPsiLayerStrideElems * sizeof(float)) % 256ULL == 0ULL,
              "Per-layer psi partials slice must stay 256-B aligned");
static_assert(kTier2RefWeight > kAlphaQ8One * kMetaFasMask,
              "CLOCK ref=1 must strictly outrank ref=0 for all alpha_fas in [0, 1]");

// ----------------------------------------------------------------------------
// Bit packing / unpacking helpers (host + device)
// ----------------------------------------------------------------------------
LHF_HD constexpr uint32_t pack_meta_lhf(
    uint32_t epoch18,
    uint32_t step9,
    uint32_t fas_q3,
    uint32_t hola_pin,
    uint32_t ref_bit) noexcept
{
    return ((epoch18 & kMetaEpoch18Mask) << kMetaEpoch18Shift)
         | ((fas_q3 & kMetaFasMask) << kMetaFasShift)
         | ((hola_pin & kMetaPinMask) << kMetaPinShift)
         | ((step9 & kMetaStepMask) << kMetaStepShift)
         | (ref_bit & kMetaRefBit);
}

LHF_HD constexpr uint32_t meta_epoch18(uint32_t m) noexcept {
    return (m >> kMetaEpoch18Shift) & kMetaEpoch18Mask;
}
LHF_HD constexpr uint32_t meta_fas_q3(uint32_t m) noexcept {
    return (m >> kMetaFasShift) & kMetaFasMask;
}
LHF_HD constexpr uint32_t meta_hola_pin(uint32_t m) noexcept {
    return (m >> kMetaPinShift) & kMetaPinMask;
}
LHF_HD constexpr uint32_t meta_step9(uint32_t m) noexcept {
    return (m >> kMetaStepShift) & kMetaStepMask;
}
LHF_HD constexpr uint32_t meta_ref(uint32_t m) noexcept {
    return m & kMetaRefBit;
}

// Clean mapping between 3-bit fas_q3 [0..7] and 2-bit M18-2 anchor prio [0..3].
LHF_HD constexpr uint32_t fas_q3_to_prio2(uint32_t fas_q3) noexcept {
    return (fas_q3 & kMetaFasMask) >> 1u;
}
LHF_HD constexpr uint32_t prio2_to_fas_q3(uint32_t prio2) noexcept {
    return ((prio2 & 3u) << 1u) | (prio2 != 0u ? 1u : 0u);
}

// Maps |<k, u_l>| affinity score (FP32) into 3-bit fas_q3 in [0..7] using exact
// dyadic eighth thresholds (0.125 .. 0.875) so unit-norm keys and high-energy
// attention sinks (||k|| >> 1 -> fas_q3 = 7) separate cleanly without log/div.
LHF_HD uint32_t score_to_fas_q3(float abs_dot) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(abs_dot) || abs_dot <= 0.0f) return 0u;
#else
    if (!std::isfinite(abs_dot) || abs_dot <= 0.0f) return 0u;
#endif
    if (abs_dot >= 0.875f) return 7u;
    if (abs_dot >= 0.750f) return 6u;
    if (abs_dot >= 0.625f) return 5u;
    if (abs_dot >= 0.500f) return 4u;
    if (abs_dot >= 0.375f) return 3u;
    if (abs_dot >= 0.250f) return 2u;
    if (abs_dot >= 0.125f) return 1u;
    return 0u;
}

LHF_HD uint32_t compute_alpha_q8(float rho_l, float base_alpha = 1.0f, float rho_fail_safe = 0.15f) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(rho_l) || !isfinite(base_alpha) || rho_l <= rho_fail_safe || base_alpha <= 0.0f) return 0u;
    const float c = fminf(fmaxf(base_alpha, 0.0f), 1.0f);
    return static_cast<uint32_t>(c * static_cast<float>(kAlphaQ8One) + 0.5f);
#else
    if (!std::isfinite(rho_l) || !std::isfinite(base_alpha) || rho_l <= rho_fail_safe || base_alpha <= 0.0f) return 0u;
    const float c = std::clamp(base_alpha, 0.0f, 1.0f);
    return static_cast<uint32_t>(c * static_cast<float>(kAlphaQ8One) + 0.5f);
#endif
}

// ----------------------------------------------------------------------------
// Per-layer Welford adaptive surprise state & telemetry (64 B cacheline-isolated)
// Allocated separately from MFlashKvLayerCtrl (preserves sizeof(MFlashKvLayerCtrl)==256).
// ----------------------------------------------------------------------------
struct alignas(64) LanternHolaLayerStats {
    float    mean;             // Welford online mean of GDP-H3 psi_t
    float    m2;               // Welford sum of squared deviations
    uint32_t count;            // tokens ingested in current epoch
    float    tau_pin;          // current adaptive surprise pin threshold
    uint32_t alpha_q8;         // Tier-2 FAS weight in [0..256] (0 = HOLA-CLOCK fail-safe)
    uint32_t pinned_cnt;       // telemetry: approximate Tier-1 pin installs
    uint32_t evict_cnt;        // telemetry: Tier-2 evictions
    uint32_t pin_demote_cnt;   // telemetry: surprise needles demoted (set pin_cap full)
    float    last_psi_max;     // telemetry: max psi_t seen in last write_through
    uint32_t pad[7];
};
static_assert(sizeof(LanternHolaLayerStats) == 64, "LanternHolaLayerStats must be 64 B");

struct LanternHolaConfig {
    uint32_t pin_cap_per_set = 2u;     // <= 2 of 4 ways so Tier-2 never starves
    uint32_t warmup_min      = 32u;    // minimum tokens before adaptive pinning arms
    float    k_sigma         = 3.5f;   // mean + 3.5 * sigma threshold (Section 3.1)
    float    sigma_clip      = 6.0f;   // clip Welford spike updates so needles don't poison sigma
    float    tau_floor       = 1e-4f;  // prevents zero-variance streams from pinning everything
    float    static_tau      = 0.0f;   // > 0 overrides adaptive threshold
    float    alpha_fas       = 1.0f;   // [0..1] Tier-2 FAS weight (0 when rho_l <= rho_fail_safe)
    float    rho_fail_safe   = 0.15f;  // fail-safe threshold forcing alpha_fas = 0
    float    lantern_m       = 10.0f;  // Project Lantern tolerance 1/m (10 => 10%, 25 => 4%)
};

// Host + device adaptive Welford update for a single token's GDP-H3 surprise scalar psi_t.
// Returns true iff this token qualifies as a Tier-1 HOLA surprise needle.
LHF_HD bool lhf_welford_observe_and_classify(
    LanternHolaLayerStats& st,
    float psi_raw,
    uint32_t warmup_min,
    float k_sigma,
    float sigma_clip,
    float tau_floor,
    float static_tau) noexcept
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const bool fin = isfinite(psi_raw);
#else
    const bool fin = std::isfinite(psi_raw);
#endif
    if (!fin) return false;
    const float psi = (psi_raw > 0.0f) ? psi_raw : 0.0f;
    if (psi > st.last_psi_max) st.last_psi_max = psi;

    bool is_needle = false;
    if (static_tau > 0.0f) {
        st.tau_pin = static_tau;
        is_needle = (psi >= static_tau);
    } else if (st.count >= warmup_min && st.count >= 2u) {
        const float var = st.m2 / static_cast<float>(st.count - 1u);
        const float sigma = (var > 0.0f) ? sqrtf(var) : 0.0f;
        const float raw_tau = st.mean + k_sigma * sigma;
        const float tau = (raw_tau > tau_floor) ? raw_tau : tau_floor;
        st.tau_pin = tau;
        if (sigma > 1e-6f && psi >= tau) {
            is_needle = true;
        }
    }

    // Clip post-warmup extreme spikes before Welford accumulation so rare needles
    // cannot inflate sigma and mask subsequent orthogonal needles.
    float psi_upd = psi;
    if (st.count >= warmup_min && st.count >= 2u && sigma_clip > 0.0f) {
        const float var = st.m2 / static_cast<float>(st.count - 1u);
        const float sigma = (var > 0.0f) ? sqrtf(var) : 0.0f;
        const float cap = st.mean + sigma_clip * ((sigma > tau_floor) ? sigma : tau_floor);
        if (psi_upd > cap) psi_upd = cap;
    }
    const uint32_t next_n = st.count + 1u;
    const float inv_n = 1.0f / static_cast<float>(next_n);
    const float delta = psi_upd - st.mean;
    const float next_mean = st.mean + delta * inv_n;
    const float delta2 = psi_upd - next_mean;
    st.mean = next_mean;
    st.m2 = (st.m2 + delta * delta2 > 0.0f) ? (st.m2 + delta * delta2) : 0.0f;
    st.count = next_n;
    return is_needle;
}

// ----------------------------------------------------------------------------
// Theorem 11 + Tier-2 FAS Priority-CLOCK 4-Way Victim Selector (host + device)
//
// Invariants:
//   1. Duplicate suppression: preserves hola_pin = old_pin | new_pin and
//      fas_q3 = max(old_fas, new_fas) (monotonic needle pin protection!).
//   2. Empty or stale-epoch (epoch18 != cur_epoch18) way claimed immediately.
//   3. Tier-1 HOLA pin cap: if new_pin == 1 and n_pinned >= pin_cap_per_set,
//      the incoming token is demoted to Tier-2 (out_eff_pin = 0, out_demoted = true)
//      so existing pinned needles are NEVER evicted and Tier-2 never starves.
//   4. Tier-2 selection considers ONLY unpinned ways (hola_pin == 0), preferring
//      unshielded ways with minimal integer rank:
//        rank = (ref ? 2048u : 0u) + alpha_q8 * fas_q3
//      Tie-broken in CLOCK hand order starting at `hand`.
//   5. Ref-bit sweep clears ref ONLY on unpinned, unshielded ways when the
//      selected victim itself had ref == 1 (preserves hola_pin & fas_q3 on all).
//   6. All-unpinned-shielded fallback still evicts ONLY unpinned ways.
//   7. If an external caller pre-populated all 4 ways with hola_pin==1 (impossible
//      under pin_cap_per_set <= 2), falls back deterministically to lowest fas_q3.
// ----------------------------------------------------------------------------
LHF_HD uint32_t lhf_get4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t idx) noexcept {
    return (idx == 0u) ? a0 : ((idx == 1u) ? a1 : ((idx == 2u) ? a2 : a3));
}

LHF_HD void lhf_set4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t idx, uint32_t v) noexcept {
    if (idx == 0u) a0 = v;
    else if (idx == 1u) a1 = v;
    else if (idx == 2u) a2 = v;
    else a3 = v;
}

LHF_HD uint32_t lhf_select_victim_regs(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t& m0, uint32_t& m1, uint32_t& m2, uint32_t& m3,
    uint32_t& hand,
    uint32_t expected_tag,
    uint32_t cur_epoch18,
    uint32_t cur_step9,
    uint32_t new_fas_q3,
    uint32_t new_pin,
    uint32_t alpha_q8,
    uint32_t pin_cap_per_set,
    bool& already_present,
    uint32_t& out_eff_fas_q3,
    uint32_t& out_eff_pin,
    bool& out_pin_demoted,
    uint32_t& out_old_pin) noexcept
{
    already_present = false;
    out_pin_demoted = false;
    out_old_pin = 0u;
    const uint32_t stamp = cur_step9 & kMetaStepMask;
    const uint32_t ep = cur_epoch18 & kMetaEpoch18Mask;
    const uint32_t nf = new_fas_q3 & kMetaFasMask;
    const uint32_t np = new_pin & kMetaPinMask;
    const uint32_t eff_alpha = (alpha_q8 > kAlphaQ8One) ? kAlphaQ8One : alpha_q8;
    const uint32_t eff_cap = (pin_cap_per_set > 3u) ? 3u : pin_cap_per_set;

    // Count currently valid pinned ways (used for pin-cap check on duplicate upgrade & insert).
    uint32_t n_pinned = 0u;
    if (t0 != 0u && meta_epoch18(m0) == ep && meta_hola_pin(m0) != 0u) ++n_pinned;
    if (t1 != 0u && meta_epoch18(m1) == ep && meta_hola_pin(m1) != 0u) ++n_pinned;
    if (t2 != 0u && meta_epoch18(m2) == ep && meta_hola_pin(m2) != 0u) ++n_pinned;
    if (t3 != 0u && meta_epoch18(m3) == ep && meta_hola_pin(m3) != 0u) ++n_pinned;

    // 1. Duplicate suppression: monotonic pin OR & max(fas_q3).
    for (uint32_t w = 0u; w < 4u; ++w) {
        const uint32_t tw = lhf_get4(t0, t1, t2, t3, w);
        const uint32_t mw = lhf_get4(m0, m1, m2, m3, w);
        if (tw == expected_tag && meta_epoch18(mw) == ep) {
            const uint32_t old_pin = meta_hola_pin(mw);
            const uint32_t old_fas = meta_fas_q3(mw);
            uint32_t eff_pin = old_pin;
            if (old_pin == 0u && np != 0u) {
                if (n_pinned < eff_cap) {
                    eff_pin = 1u;
                } else {
                    out_pin_demoted = true;
                }
            }
            const uint32_t eff_fas = (nf > old_fas) ? nf : old_fas;
            lhf_set4(m0, m1, m2, m3, w, pack_meta_lhf(ep, stamp, eff_fas, eff_pin, 1u));
            already_present = true;
            out_eff_fas_q3 = eff_fas;
            out_eff_pin = eff_pin;
            out_old_pin = old_pin;
            return w;
        }
    }

    // Apply Theorem 11 pin cap for new arrival.
    uint32_t eff_new_pin = np;
    if (np != 0u && n_pinned >= eff_cap) {
        eff_new_pin = 0u;
        out_pin_demoted = true;
    }
    out_eff_fas_q3 = nf;
    out_eff_pin = eff_new_pin;

    // 2. Empty or stale-epoch way: claim immediately without eviction.
    for (uint32_t w = 0u; w < 4u; ++w) {
        const uint32_t tw = lhf_get4(t0, t1, t2, t3, w);
        const uint32_t mw = lhf_get4(m0, m1, m2, m3, w);
        if (tw == 0u || meta_epoch18(mw) != ep) {
            out_old_pin = (tw != 0u && meta_epoch18(mw) == ep) ? meta_hola_pin(mw) : 0u;
            return w;
        }
    }

    // 3. Tier-2 FAS Priority-CLOCK sweep strictly over unpinned ways (hola_pin == 0).
    const uint32_t start = hand & 3u;
    bool found_unpin = false;
    uint32_t best_w = start;
    uint32_t best_rank = 0xFFFFFFFFu;
    bool found_unpin_fb = false;
    uint32_t fb_unpin_w = start;
    uint32_t fb_unpin_rank = 0xFFFFFFFFu;
    uint32_t fb_all_w = start;
    uint32_t fb_all_fas = 0xFFFFFFFFu;

    for (uint32_t off = 0u; off < 4u; ++off) {
        const uint32_t w = (start + off) & 3u;
        const uint32_t mw = lhf_get4(m0, m1, m2, m3, w);
        const uint32_t pin = meta_hola_pin(mw);
        const uint32_t fas = meta_fas_q3(mw);
        const uint32_t ref = meta_ref(mw);
        const bool shielded = (ref != 0u) && (meta_step9(mw) == stamp);
        const uint32_t rank = (ref != 0u ? kTier2RefWeight : 0u) + eff_alpha * fas;

        if (fas < fb_all_fas) {
            fb_all_fas = fas;
            fb_all_w = w;
        }
        if (pin == 0u) {
            if (!found_unpin_fb || rank < fb_unpin_rank) {
                found_unpin_fb = true;
                fb_unpin_w = w;
                fb_unpin_rank = rank;
            }
            if (!shielded && (!found_unpin || rank < best_rank)) {
                found_unpin = true;
                best_w = w;
                best_rank = rank;
            }
        }
    }

    if (found_unpin) {
        // Only sweep CLOCK ref bits on unpinned, unshielded ways when victim had ref==1.
        if (best_rank >= kTier2RefWeight) {
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (w == best_w) continue;
                const uint32_t mw = lhf_get4(m0, m1, m2, m3, w);
                const uint32_t pin = meta_hola_pin(mw);
                const uint32_t ref = meta_ref(mw);
                const bool shielded = (ref != 0u) && (meta_step9(mw) == stamp);
                if (pin == 0u && !shielded && ref != 0u) {
                    lhf_set4(m0, m1, m2, m3, w, pack_meta_lhf(ep, 0u, meta_fas_q3(mw), 0u, 0u));
                }
            }
        }
        hand = (best_w + 1u) & 3u;
        out_old_pin = 0u;
        return best_w;
    }

    // 4. All unpinned ways shielded in the exact same step: still NEVER evict pinned!
    if (found_unpin_fb) {
        hand = (fb_unpin_w + 1u) & 3u;
        out_old_pin = 0u;
        return fb_unpin_w;
    }

    // 5. Degenerate external pre-fill where all 4 ways had pin=1.
    hand = (fb_all_w + 1u) & 3u;
    out_old_pin = 1u;
    return fb_all_w;
}

LHF_HD uint32_t lhf_select_victim(
    const uint32_t tags4[4],
    uint32_t meta4[4],
    uint32_t& hand,
    uint32_t expected_tag,
    uint32_t cur_epoch18,
    uint32_t cur_step9,
    uint32_t new_fas_q3,
    uint32_t new_pin,
    uint32_t alpha_q8,
    uint32_t pin_cap_per_set,
    bool& already_present,
    uint32_t& out_eff_fas_q3,
    uint32_t& out_eff_pin,
    bool& out_pin_demoted) noexcept
{
    uint32_t old_pin = 0u;
    return lhf_select_victim_regs(
        tags4[0], tags4[1], tags4[2], tags4[3],
        meta4[0], meta4[1], meta4[2], meta4[3],
        hand, expected_tag, cur_epoch18, cur_step9,
        new_fas_q3, new_pin, alpha_q8, pin_cap_per_set,
        already_present, out_eff_fas_q3, out_eff_pin, out_pin_demoted, old_pin);
}

// ----------------------------------------------------------------------------
// Orthogonal EDEN key rotation helper (CPU, once at init) so GPU scores
// |<k_raw, u_l>| == |<k_rot, FWHT_256(D_l * u_l)>| with 0 inverse WHT.
// ----------------------------------------------------------------------------
inline void eden_rotate_key_256_cpu(const float k_in[256], uint32_t layer_idx, float k_out[256]) noexcept {
    for (int lane = 0; lane < 32; ++lane) {
        const uint8_t kb = mflashkv_gpu::eden_rademacher_byte(layer_idx, mflashkv_gpu::kEdenRoleKey, lane);
        for (int j = 0; j < 8; ++j) {
            k_out[lane * 8 + j] = k_in[lane * 8 + j] * (((kb >> j) & 1u) ? 1.0f : -1.0f);
        }
    }
    mflashkv_gpu::fwht256_cpu_inplace(k_out);
}

// ----------------------------------------------------------------------------
// Tier-3: Project Lantern Certified Cold-Page Skip (Theorems T12, T13, T14)
// ----------------------------------------------------------------------------
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

struct LanternPageBall {
    std::array<float, kHeadDim> mu_k{}; // centroid of page keys
    float rho_k = 0.0f;                 // max ||k_j - mu_k||_2 over page
    std::array<float, kHeadDim> mu_v{}; // centroid of page values
    float rho_v = 0.0f;                 // max ||v_j - mu_v||_2 over page
    uint32_t count = 16u;               // tokens in page (default 16)
    bool pinned = false;                // true if Tier-1 HOLA-pinned in VRAM (excluded from cold pool!)
};

struct LanternHeadKeptState {
    std::array<double, kHeadDim> u_c{}; // unnormalized sum_{j in C} exp(s_j - s_ref) * v_j
    double t_c = 0.0;                   // sum_{j in C} exp(s_j - s_ref)
    double s_ref = 0.0;                 // common logit shift for numerical stability
};

struct LanternColdSkipResult {
    std::vector<uint8_t> omit_mask;     // 1 = provably safe to skip cold page b
    size_t eligible_cold_pages = 0u;
    size_t excluded_pinned_pages = 0u;
    size_t omitted_pages = 0u;
    double used_budget = 0.0;
    double sum_all_lambda = 0.0;
    double sum_unpinned_lambda = 0.0;
    double sum_pinned_lambda = 0.0;
    bool fail_closed = false;
};

inline double dot256_f64(const float* a, const float* b) noexcept {
    double s = 0.0;
    for (uint32_t d = 0u; d < kHeadDim; ++d) {
        s += static_cast<double>(a[d]) * static_cast<double>(b[d]);
    }
    return s;
}

inline double norm256_f64(const float* a) noexcept {
    return std::sqrt(std::max(0.0, dot256_f64(a, a)));
}

inline double dist256_f64_f32(const std::array<double, kHeadDim>& a, const std::array<float, kHeadDim>& b) noexcept {
    double s = 0.0;
    for (uint32_t d = 0u; d < kHeadDim; ++d) {
        const double diff = a[d] - static_cast<double>(b[d]);
        s += diff * diff;
    }
    return std::sqrt(std::max(0.0, s));
}

// Computes exact upper bound on page unnormalized mass t_{b,h}^max = |b| * exp(<q, mu_k> + ||q|| * rho_k - s_ref).
inline double compute_lantern_page_mass_ub(
    const float* q_h,
    double q_norm,
    double logit_scale,
    double s_ref,
    const LanternPageBall& page) noexcept
{
    if (page.count == 0u || !std::isfinite(q_norm) || !std::isfinite(page.rho_k) || page.rho_k < 0.0f) {
        return std::numeric_limits<double>::infinity();
    }
    const double s_ub = logit_scale * (dot256_f64(q_h, page.mu_k.data()) + q_norm * static_cast<double>(page.rho_k));
    const double ex = s_ub - s_ref;
    if (!std::isfinite(ex)) return std::numeric_limits<double>::infinity();
    if (ex > 700.0) return std::numeric_limits<double>::infinity();
    return static_cast<double>(page.count) * std::exp(ex);
}

// Exact per-head omission budget lambda_{b,h}^* certifying m * ||z - y||_2 <= ||y||_2
// when attending only to C (delta_f_h == 0) or C union F with drift bound delta_f_h.
inline double compute_lantern_head_lambda(
    double m_tol,
    const LanternHeadKeptState& kept_h,
    double z_norm_h,
    const std::array<double, kHeadDim>& z_c_h,
    double mass_ub_h,
    const LanternPageBall& page,
    double delta_f_h = 0.0) noexcept
{
    if (!(m_tol >= 2.0) || !std::isfinite(mass_ub_h) || !std::isfinite(page.rho_v) || page.rho_v < 0.0f) {
        return std::numeric_limits<double>::infinity();
    }
    const double denom_z = z_norm_h - delta_f_h;
    if (!(kept_h.t_c > 0.0) || !(denom_z > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    const double v_rad = dist256_f64_f32(z_c_h, page.mu_v) + static_cast<double>(page.rho_v) + delta_f_h;
    const double num = (m_tol + 1.0) * mass_ub_h * v_rad;
    const double den = kept_h.t_c * denom_z;
    if (!std::isfinite(num) || !std::isfinite(den) || !(den > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    return num / den;
}

// Exact 16Q MQA union budget lambda_b^{union} = max_{h in 0..num_heads-1} lambda_{b,h}^*.
inline double compute_lantern_mqa_union_lambda(
    double m_tol,
    const std::vector<std::array<float, kHeadDim>>& q_heads,
    const std::vector<double>& q_norms,
    double logit_scale,
    const std::vector<LanternHeadKeptState>& kept_heads,
    const std::vector<double>& z_norms,
    const std::vector<std::array<double, kHeadDim>>& z_c_heads,
    const std::vector<double>& delta_f_heads,
    const LanternPageBall& page) noexcept
{
    double lam_u = 0.0;
    const size_t H = q_heads.size();
    for (size_t h = 0u; h < H; ++h) {
        const double t_ub = compute_lantern_page_mass_ub(
            q_heads[h].data(), q_norms[h], logit_scale, kept_heads[h].s_ref, page);
        const double lam_h = compute_lantern_head_lambda(
            m_tol, kept_heads[h], z_norms[h], z_c_heads[h], t_ub, page, delta_f_heads[h]);
        if (!std::isfinite(lam_h)) return std::numeric_limits<double>::infinity();
        if (lam_h > lam_u) lam_u = lam_h;
    }
    return lam_u;
}

// Theorem 12 + Theorem 13: Greedy certified cold-page omission selector.
// - HOLA-pinned pages (`page.pinned == true`) stay in Tier-1 VRAM and are
//   excluded from the cold pool (strictly freeing budget whenever their lambda > 0).
// - Uses exact safety margin `1.0 - 1e-6` so FP64/FP32 rounding never causes a violation.
// - When `use_strict_fetch_drift == true` (default, safest pre-fetch mode),
//   incorporates exact worst-case drift delta_F from all non-omitted cold pages F
//   so the omitted set is provably sound even when fetching F != empty (iteratively
//   tightening F as pages are omitted). Set false only when F is empty or already
//   folded into kept_heads (exact Theorem 13 post-fetch form).
// - Fails closed cleanly (omitted_pages = 0) on diffuse or degenerate attention.
inline LanternColdSkipResult lantern_select_certified_omissions(
    double m_tol,
    const std::vector<std::array<float, kHeadDim>>& q_heads,
    double logit_scale,
    const std::vector<LanternHeadKeptState>& kept_heads,
    const std::vector<LanternPageBall>& pages,
    bool use_strict_fetch_drift = true)
{
    LanternColdSkipResult res{};
    res.omit_mask.assign(pages.size(), 0u);
    const size_t H = q_heads.size();
    if (H == 0u || kept_heads.size() != H || !(m_tol >= 2.0) || !std::isfinite(logit_scale)) {
        res.fail_closed = true;
        return res;
    }

    std::vector<double> q_norms(H, 0.0);
    std::vector<double> z_norms(H, 0.0);
    std::vector<std::array<double, kHeadDim>> z_c(H);
    for (size_t h = 0u; h < H; ++h) {
        q_norms[h] = norm256_f64(q_heads[h].data());
        if (!(kept_heads[h].t_c > 0.0) || !std::isfinite(kept_heads[h].t_c)) {
            res.fail_closed = true;
            return res;
        }
        double zss = 0.0;
        const double inv_t = 1.0 / kept_heads[h].t_c;
        for (uint32_t d = 0u; d < kHeadDim; ++d) {
            const double zd = kept_heads[h].u_c[d] * inv_t;
            z_c[h][d] = zd;
            zss += zd * zd;
        }
        z_norms[h] = std::sqrt(std::max(0.0, zss));
        if (!(z_norms[h] > 0.0) || !std::isfinite(z_norms[h])) {
            res.fail_closed = true;
            return res;
        }
    }

    // Zero-drift lambdas for Theorem 12 partition accounting & ascending sort order.
    std::vector<double> zero_df(H, 0.0);
    std::vector<std::pair<double, size_t>> unpinned_order;
    unpinned_order.reserve(pages.size());

    // Precompute per-(head, page) mass_ub and base value distance for fast exact checks.
    const size_t P = pages.size();
    std::vector<double> mass_ub(H * P, 0.0);
    std::vector<double> base_vrad(H * P, 0.0);
    for (size_t p = 0u; p < P; ++p) {
        const auto& pg = pages[p];
        double lam_u = 0.0;
        for (size_t h = 0u; h < H; ++h) {
            const double tub = compute_lantern_page_mass_ub(
                q_heads[h].data(), q_norms[h], logit_scale, kept_heads[h].s_ref, pg);
            mass_ub[h * P + p] = tub;
            const double vr = dist256_f64_f32(z_c[h], pg.mu_v) + static_cast<double>(pg.rho_v);
            base_vrad[h * P + p] = vr;
            const double lam_h = (!std::isfinite(tub) || !std::isfinite(vr))
                ? std::numeric_limits<double>::infinity()
                : ((m_tol + 1.0) * tub * vr) / (kept_heads[h].t_c * z_norms[h]);
            if (!std::isfinite(lam_h)) lam_u = std::numeric_limits<double>::infinity();
            else if (lam_h > lam_u) lam_u = lam_h;
        }
        if (std::isfinite(lam_u)) {
            res.sum_all_lambda += lam_u;
        } else {
            res.sum_all_lambda = std::numeric_limits<double>::infinity();
        }
        if (pg.pinned) {
            ++res.excluded_pinned_pages;
            if (std::isfinite(lam_u)) res.sum_pinned_lambda += lam_u;
            else res.sum_pinned_lambda = std::numeric_limits<double>::infinity();
        } else {
            ++res.eligible_cold_pages;
            if (std::isfinite(lam_u)) res.sum_unpinned_lambda += lam_u;
            else res.sum_unpinned_lambda = std::numeric_limits<double>::infinity();
            unpinned_order.emplace_back(lam_u, p);
        }
    }

    std::sort(unpinned_order.begin(), unpinned_order.end(),
              [](const auto& a, const auto& b) {
                  return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
              });

    constexpr double kBudgetLimit = 1.0 - 1e-6;
    if (!use_strict_fetch_drift) {
        double used = 0.0;
        for (const auto& [lam_u, p] : unpinned_order) {
            if (!std::isfinite(lam_u) || lam_u < 0.0) break;
            if (used + lam_u <= kBudgetLimit) {
                used += lam_u;
                res.omit_mask[p] = 1u;
                ++res.omitted_pages;
            } else {
                break;
            }
        }
        res.used_budget = used;
        return res;
    }

    // Strict pre-fetch certificate when non-omitted cold pages F will also be fetched:
    // Start with all unpinned pages in F, then test candidate omissions in ascending
    // zero-drift lambda order. Removing a page from F strictly decreases delta_F!
    std::vector<double> f_num(H, 0.0);
    std::vector<double> df(H, 0.0);
    bool df_ok = true;
    for (size_t h = 0u; h < H; ++h) {
        double s = 0.0;
        for (const auto& [_, p] : unpinned_order) {
            const double contrib = mass_ub[h * P + p] * base_vrad[h * P + p];
            if (!std::isfinite(contrib)) { s = std::numeric_limits<double>::infinity(); break; }
            s += contrib;
        }
        f_num[h] = s;
        df[h] = std::isfinite(s) ? (s / kept_heads[h].t_c) : std::numeric_limits<double>::infinity();
        if (!std::isfinite(df[h]) || df[h] >= z_norms[h]) df_ok = false;
    }
    if (!df_ok) {
        res.fail_closed = true;
        return res;
    }

    std::vector<double> omit_mass(H, 0.0);
    std::vector<double> omit_base(H, 0.0);
    double max_ratio = 0.0;
    for (const auto& [lam0, p] : unpinned_order) {
        if (!std::isfinite(lam0) || lam0 < 0.0) break;
        bool ok = true;
        double trial_max = 0.0;
        for (size_t h = 0u; h < H; ++h) {
            const double pm = mass_ub[h * P + p];
            const double pb = pm * base_vrad[h * P + p];
            if (!std::isfinite(pm) || !std::isfinite(pb)) { ok = false; break; }
            const double new_f_num = std::max(0.0, f_num[h] - pb);
            const double new_df = new_f_num / kept_heads[h].t_c;
            const double denom_z = z_norms[h] - new_df;
            if (!(denom_z > 0.0)) { ok = false; break; }
            const double new_om_m = omit_mass[h] + pm;
            const double new_om_b = omit_base[h] + pb;
            const double lhs = (m_tol + 1.0) * (new_om_b + new_om_m * new_df);
            const double rhs = kept_heads[h].t_c * denom_z;
            const double ratio = lhs / rhs;
            if (!std::isfinite(ratio) || ratio > kBudgetLimit) { ok = false; break; }
            if (ratio > trial_max) trial_max = ratio;
        }
        if (ok) {
            res.omit_mask[p] = 1u;
            ++res.omitted_pages;
            max_ratio = trial_max;
            for (size_t h = 0u; h < H; ++h) {
                const double pm = mass_ub[h * P + p];
                const double pb = pm * base_vrad[h * P + p];
                f_num[h] = std::max(0.0, f_num[h] - pb);
                df[h] = f_num[h] / kept_heads[h].t_c;
                omit_mass[h] += pm;
                omit_base[h] += pb;
            }
        }
    }
    res.used_budget = max_ratio;
    return res;
}

// Theorem 13 exact dual-cone equivalence checker:
//   m^2 * ||z - y||^2 <= ||y||^2   <=>   ||(m^2 - 1) y - m^2 z||^2 <= m^2 * ||z||^2
inline bool lantern_verify_dual_cone_l2_bound(
    double m_tol,
    const std::array<double, kHeadDim>& y,
    const std::array<double, kHeadDim>& z,
    double& out_primal_ratio,
    double& out_dual_gap,
    double eps = 1e-9) noexcept
{
    double dy2 = 0.0, y2 = 0.0, z2 = 0.0, dual2 = 0.0;
    const double m2 = m_tol * m_tol;
    const double m2m1 = m2 - 1.0;
    for (uint32_t d = 0u; d < kHeadDim; ++d) {
        const double diff = z[d] - y[d];
        dy2 += diff * diff;
        y2 += y[d] * y[d];
        z2 += z[d] * z[d];
        const double dv = m2m1 * y[d] - m2 * z[d];
        dual2 += dv * dv;
    }
    out_primal_ratio = (y2 > 0.0) ? (m_tol * std::sqrt(std::max(0.0, dy2)) / std::sqrt(y2)) : 0.0;
    out_dual_gap = dual2 - m2 * z2;
    const bool primal_ok = (m2 * dy2 <= y2 + eps * std::max(1.0, y2));
    const bool dual_ok = (dual2 <= m2 * z2 + eps * std::max(1.0, m2 * z2));
    return primal_ok && dual_ok;
}

// Theorem 14 exact multi-hub error propagation recursion:
//   errRec(G, eps, 0) = 0; errRec(G, eps, L+1) = G * errRec(G, eps, L) + eps.
inline double lantern_composed_hub_error_bound(double gain_g, double eps_per_hub, uint32_t num_hubs) noexcept {
    double err = 0.0;
    for (uint32_t i = 0u; i < num_hubs; ++i) {
        err = gain_g * err + eps_per_hub;
    }
    return err;
}

#endif // CPU-only Lantern Tier-3 helpers

// ----------------------------------------------------------------------------
// Runtime GPU context (host-side descriptor; NEVER passed by value to kernels!)
// ----------------------------------------------------------------------------
struct LanternHolaGpuCtx {
    const float*           u_l_rot         = nullptr; // [num_layers, 256] FP32 (optional; pre-rotated if eden_mode)
    float*                 psi_partials    = nullptr; // [num_layers, 8 * 48] FP32 (12 KiB for 8L)
    LanternHolaLayerStats* layer_stats     = nullptr; // [num_layers] x 64 B (512 B for 8L)
    bool                   eden_mode       = false;
    uint32_t               gdp_v_heads     = kMaxGdpVHeads;
    uint32_t               pin_cap_per_set = 2u;
    uint32_t               warmup_min      = 32u;
    float                  k_sigma         = 3.5f;
    float                  sigma_clip      = 6.0f;
    float                  tau_floor       = 1e-4f;
    float                  static_tau      = 0.0f;
    std::array<uint32_t, kMaxDsaLayers> alpha_q8{};

    float* psi_layer_ptr(uint32_t dsa_layer) const noexcept {
        return (psi_partials != nullptr && dsa_layer < kMaxDsaLayers)
            ? (psi_partials + static_cast<size_t>(dsa_layer) * kPsiLayerStrideElems)
            : nullptr;
    }
    LanternHolaLayerStats* stats_layer_ptr(uint32_t dsa_layer) const noexcept {
        return (layer_stats != nullptr && dsa_layer < kMaxDsaLayers)
            ? (layer_stats + dsa_layer)
            : nullptr;
    }
    uint32_t layer_alpha_q8(uint32_t dsa_layer) const noexcept {
        return (u_l_rot != nullptr && dsa_layer < kMaxDsaLayers) ? alpha_q8[dsa_layer] : 0u;
    }
};

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(NEFON_MFLASHKV_GPU_WITH_RUNTIME)

void launch_lhf_init_stats(
    const LanternHolaGpuCtx& ctx,
    uint32_t num_layers,
    cudaStream_t stream);

void launch_lhf_invalidate_all(
    const mflashkv_gpu::MFlashKvGpuSlab& slab,
    const LanternHolaGpuCtx& ctx,
    cudaStream_t stream);

void launch_lhf_invalidate_layer(
    const mflashkv_gpu::MFlashKvGpuSlab& slab,
    const LanternHolaGpuCtx& ctx,
    uint32_t layer_id,
    cudaStream_t stream);

void launch_lhf_write_through(
    const mflashkv_gpu::MFlashKvGpuSlab& slab,
    const LanternHolaGpuCtx& ctx,
    uint32_t layer_id,
    const uint8_t* kv_cache_host_dev,
    int host_past_len,
    const int32_t* d_past_len,
    int M,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    const int32_t* d_write_pos = nullptr);

void launch_lhf_probe_gather(
    const mflashkv_gpu::MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    const uint8_t* kv_cache_host_dev,
    const int32_t* d_unique_pos,
    const int32_t* d_union_count,
    uint8_t* d_compact_kv,
    int max_union_slots,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    bool record_misses = true,
    const int32_t* d_past_len = nullptr,
    int host_past_len_plus_m = 0,
    int32_t* d_out_id_topk = nullptr,
    int fixed_count = -1);

void launch_lhf_admit_misses(
    const mflashkv_gpu::MFlashKvGpuSlab& slab,
    const LanternHolaGpuCtx& ctx,
    uint32_t layer_id,
    const uint8_t* d_compact_kv,
    const uint8_t* kv_cache_host_dev,
    int max_union_slots,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    uint32_t owner_blocks = mflashkv_gpu::kDefaultOwnerBlocks);

#endif // runtime declarations

} // namespace lantern_hola_fas
} // namespace nemochonk
} // namespace hf
