#pragma once
// ============================================================================
// Wave-92 Part B: Surprise-Escalated-KV Policy, HBM2 Budget Verifier &
//                 Zero-B-Delta Tier-0 Robbins-Monro Quantile Pinning
//
// Core v7.5-S Companion Family #8 (`surprise_kv_policy_p02_v1.json` / `p05`):
//   - Strictly default-OFF (`NEFON_SURPRISE_KV_POLICY_PATH=""`, 0 B VRAM delta).
//   - Reuses W87-T3's exact 32-bit `meta_l` pin bit (`kMetaHolaPinBit == 10`,
//     `kMetaHolaPinWordMask == 0x00000400u`, 0 B base-row metadata delta!).
//   - Exact `__uint128_t` HBM2 integer budget verification proving:
//       * p02 (residual 336 B): 15,298,560,000 B (14.248 GiB) <= 15.0 GiB (PASS)
//       * p02 (dual 576+4 B):   15,532,800,000 B (14.466 GiB) <= 15.0 GiB (PASS)
//       * p05 (residual 336 B): 15,782,400,000 B (14.699 GiB) <= 15.0 GiB (PASS)
//       * p05 (dual 576+4 B):   16,368,000,000 B (15.244 GiB) >  15.0 GiB (FAIL-CLOSED!)
//       * Uniform K4V4:         18,048,000,000 B (16.809 GiB) >  15.0 GiB (FAIL-CLOSED!)
//       * All K8V8:             31,104,000,000 B (28.968 GiB) >  15.0 GiB (FAIL-CLOSED!)
//   - Tier-0 XTX pinning reuses `LanternHolaLayerStats::pad[0..5]` (0 B VRAM delta,
//     preserves `sizeof(LanternHolaLayerStats) == 64` and W87-T3 kernel signatures!).
//
// Pure C++20 standalone header on CPU; __host__ __device__ helpers enabled on HIP/CUDA.
// ============================================================================

#include "nemochonk_lantern_hola_fas.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include <fstream>
#include <sstream>
#include "json.hpp"
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SKV_HD __host__ __device__ __forceinline__
#else
#define SKV_HD inline
#endif

namespace hf {
namespace nemochonk {
namespace surprise_kv {

// Compile-time pin to W87-T3 Lantern-HOLA-FAS Theorem 15 meta_l contract (0 B delta).
//   [31:14] epoch         (18 bits: 0..262,143)
//   [13:12] fas_q3_hi     ( 2 bits: bit 13 preserves Lantern clock_tier_2bit fas_hi >= 4)
//   [11]    k8v8_resident ( 1 bit : K8V8 side-pool residency; borrows fas_q3 LSB
//                           so hola_pin [10] is NEVER cleared on ring eviction!)
//   [10]    hola_pin      ( 1 bit : Lantern-HOLA-FAS Tier-1 BOS/needle anchor pin)
//   [9:1]   step_stamp    ( 9 bits: 0..511)
//   [0]     ref           ( 1 bit : CLOCK reference bit)
inline constexpr uint32_t kMetaRefBitShift       = 0u;
inline constexpr uint32_t kMetaStepShift         = 1u;
inline constexpr uint32_t kMetaHolaPinBit        = 10u;
inline constexpr uint32_t kMetaHolaPinWordMask   = 0x00000400u;
inline constexpr uint32_t kMetaK8V8ResidentBit   = 11u;
inline constexpr uint32_t kMetaK8V8ResidentMask  = 1u << kMetaK8V8ResidentBit; // 0x00000800u
inline constexpr uint32_t kMetaFasQ3HiShift      = 12u;
inline constexpr uint32_t kMetaFasQ3HiMask       = 0x00000003u;
inline constexpr uint32_t kMetaFasQ3Shift        = 11u;
inline constexpr uint32_t kMetaFasQ3Mask         = 0x00000007u;
inline constexpr uint32_t kMetaEpochShift        = 14u;
inline constexpr uint32_t kMetaEpochMask         = 0x0003FFFFu;
static_assert(kMetaHolaPinBit == hf::nemochonk::lantern_hola_fas::kMetaPinShift,
              "kMetaHolaPinBit must match W87-T3 kMetaPinShift (10)");
static_assert(kMetaHolaPinWordMask == hf::nemochonk::lantern_hola_fas::kMetaPinBit,
              "kMetaHolaPinWordMask must match W87-T3 kMetaPinBit (0x00000400u)");
static_assert(kMetaK8V8ResidentBit != kMetaHolaPinBit,
              "kMetaK8V8ResidentBit (11) must stay disjoint from kMetaHolaPinBit (10)");
static_assert((kMetaK8V8ResidentMask & kMetaHolaPinWordMask) == 0u,
              "k8v8_resident mask must never overlap hola_pin mask");
static_assert(kMetaFasQ3HiShift == kMetaK8V8ResidentBit + 1u,
              "fas_q3_hi must occupy [13:12] immediately above k8v8_resident [11]");

inline constexpr uint32_t kNoSideSlot                       = 0xFFFFFFFFu;
inline constexpr uint32_t kInvalidSlot                      = kNoSideSlot;
inline constexpr uint32_t kEmptyRowKey                      = kNoSideSlot;
inline constexpr uint32_t kMaxRowIdx                        = 0x07FFFFFFu; // matches mFlashKV 27-bit row tag
inline constexpr uint32_t kBaseK4V2Bytes                    = 240u;
inline constexpr uint32_t kUniformK4V4Bytes                 = 304u;
inline constexpr uint32_t kPromotedK8V8Bytes                = 576u;
inline constexpr uint32_t kIndexerInt4Bytes                 = 72u;
inline constexpr uint32_t kDeltaK8V8Bytes                   = kPromotedK8V8Bytes - kBaseK4V2Bytes; // 336u
inline constexpr uint32_t kDefaultSidePoolIndexBytesPerSlot = 20u; // 2x4B keys + 2x4B slots + 4B slot_to_row
inline constexpr uint64_t kProViiHbm2CapBytes               = 16106127360ULL; // 15.0 GiB exact
inline constexpr float    kDefaultQuantileLr                = 0.05f;
inline constexpr float    kDefaultTauFloor                  = 1e-4f;

enum class SidePoolStorageMode : uint8_t {
    DualAdditive576B  = 0, // Untouched 240 B base + additive 576 B K8V8 side-pool + hash table overhead
    ResidualDelta336B = 1, // 240 B base + 336 B high-bit residual delta side-pool (Lean Y1 replacement law)
};

// meta_l[10] hola_pin & meta_l[11] k8v8_resident helpers (host + device)
SKV_HD constexpr bool meta_is_hola_pinned(uint32_t meta_word) noexcept {
    return (meta_word & kMetaHolaPinWordMask) != 0u;
}
SKV_HD constexpr uint32_t meta_set_hola_pin(uint32_t meta_word, bool pinned) noexcept {
    return pinned ? (meta_word | kMetaHolaPinWordMask) : (meta_word & ~kMetaHolaPinWordMask);
}
SKV_HD constexpr bool meta_is_k8v8_resident(uint32_t meta_word) noexcept {
    return (meta_word & kMetaK8V8ResidentMask) != 0u;
}
SKV_HD constexpr uint32_t meta_set_k8v8_resident(uint32_t meta_word, bool resident) noexcept {
    return resident ? (meta_word | kMetaK8V8ResidentMask) : (meta_word & ~kMetaK8V8ResidentMask);
}

// Device-safe hash helper (splitmix32 finalizer) & POD SidePoolDeviceView (e8fda8a P1-8)
SKV_HD constexpr uint32_t hash_row_idx(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

struct SidePoolDeviceView {
    const uint32_t* keys       = nullptr;
    const uint32_t* slots      = nullptr;
    uint32_t        table_mask = 0u;
};

SKV_HD bool device_lookup(
    const SidePoolDeviceView& view,
    uint32_t row_idx,
    uint32_t* slot_out = nullptr) noexcept
{
    if (view.keys == nullptr || view.slots == nullptr || view.table_mask == 0u ||
        row_idx > kMaxRowIdx) {
        return false;
    }
    uint32_t idx = hash_row_idx(row_idx) & view.table_mask;
    for (uint32_t probe = 0u; ; ++probe) {
        const uint32_t k = view.keys[idx];
        if (k == kEmptyRowKey) {
            return false;
        }
        if (k == row_idx) {
            if (slot_out != nullptr) {
                *slot_out = view.slots[idx];
            }
            return true;
        }
        if (probe == view.table_mask) {
            return false;
        }
        idx = (idx + 1u) & view.table_mask;
    }
}

// Fast path for Top-2048 GPU gather: rejects non-K8V8-resident rows via dedicated
// meta_l[11] k8v8_resident bit without conflating Lantern-HOLA-FAS Tier-1 anchor bit [10].
SKV_HD bool device_lookup_with_meta(
    const SidePoolDeviceView& view,
    uint32_t row_idx,
    uint32_t meta_word,
    uint32_t* slot_out = nullptr) noexcept
{
    if (!meta_is_k8v8_resident(meta_word)) {
        return false;
    }
    return device_lookup(view, row_idx, slot_out);
}

// Scalar Y4 GDP-H3 Frobenius innovation helpers (e8fda8a parity)
SKV_HD constexpr float gdp_h3_frobenius_innovation_sq(
    float beta,
    float resid_norm_sq) noexcept
{
    return (beta * beta) * resid_norm_sq;
}
SKV_HD constexpr double gdp_h3_frobenius_innovation_sq_f64(
    double beta,
    double resid_norm_sq) noexcept
{
    return (beta * beta) * resid_norm_sq;
}
SKV_HD constexpr float gdp_h3_frobenius_innovation_sq_general(
    float beta,
    float resid_norm_sq,
    float k_norm_sq) noexcept
{
    return (beta * beta) * resid_norm_sq * k_norm_sq;
}
SKV_HD constexpr uint64_t side_pool_bytes_per_slot(
    SidePoolStorageMode mode,
    uint64_t b_lo_bytes = kBaseK4V2Bytes,
    uint64_t b_hi_bytes = kPromotedK8V8Bytes,
    uint64_t index_overhead_bytes_per_slot = kDefaultSidePoolIndexBytesPerSlot) noexcept
{
    if (mode == SidePoolStorageMode::ResidualDelta336B) {
        return (b_hi_bytes > b_lo_bytes) ? (b_hi_bytes - b_lo_bytes) : 0u;
    }
    return b_hi_bytes + index_overhead_bytes_per_slot;
}

// ----------------------------------------------------------------------------
// Host + Device: exact GDP-H3 Frobenius innovation identity from
// surprise_kv_policy_v1.json:
//   ||S_t - S_{t-1}||_F^2 = beta_t^2 * ||v_t - S_{t-1} k_t||_2^2 = sum(dv * dv)
// for unit-norm k_t (dv = beta_t * err).
// Note: W87-T3's GPU partial stream (nemochonk_kernels.cu:5751) emits the
// monotone innovation proxy sum(err * dv) = beta_t * ||err||_2^2 (preserved
// unmodified for W87-T3 bit-identity).
// ----------------------------------------------------------------------------
SKV_HD float gdp_h3_frobenius_innovation_sq(
    float beta_t,
    const float* err_vec,
    int dim) noexcept
{
    if (err_vec == nullptr || dim <= 0) return 0.0f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(beta_t)) return 0.0f;
#else
    if (!std::isfinite(beta_t)) return 0.0f;
#endif
    float acc = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float dv = beta_t * err_vec[i];
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        acc = fmaf(dv, dv, acc);
#else
        acc = std::fma(dv, dv, acc);
#endif
    }
    return acc;
}

// ----------------------------------------------------------------------------
// Host + Device: Robbins-Monro online p_hi quantile tracker packed inside
// `LanternHolaLayerStats::pad[0..5]` (0 B VRAM delta, sizeof == 64 preserved!).
//
//   pad[0]: float    q_tau        (adaptive quantile threshold)
//   pad[1]: float    q_lr         (learning rate; 0.0f = legacy W87-T3 Welford!)
//   pad[2]: float    target_p_hi  (target tail fraction; 0.0f = legacy Welford!)
//   pad[3]: float    q_ema_mean   (scale EMA of psi_t)
//   pad[4]: uint32_t q_pin_hits   (pins issued under RM controller in current epoch)
//   pad[5]: uint32_t q_obs_cnt    (observations in current epoch)
//   pad[6]: uint32_t reserved     (0u)
// ----------------------------------------------------------------------------
SKV_HD float skv_u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

SKV_HD uint32_t skv_f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

SKV_HD float rm_get_q_tau(const lantern_hola_fas::LanternHolaLayerStats& st) noexcept {
    return skv_u32_to_f32(st.pad[0]);
}
SKV_HD float rm_get_q_lr(const lantern_hola_fas::LanternHolaLayerStats& st) noexcept {
    return skv_u32_to_f32(st.pad[1]);
}
SKV_HD float rm_get_target_p_hi(const lantern_hola_fas::LanternHolaLayerStats& st) noexcept {
    return skv_u32_to_f32(st.pad[2]);
}
SKV_HD float rm_get_q_ema_mean(const lantern_hola_fas::LanternHolaLayerStats& st) noexcept {
    return skv_u32_to_f32(st.pad[3]);
}
SKV_HD uint32_t rm_get_pin_hits(const lantern_hola_fas::LanternHolaLayerStats& st) noexcept {
    return st.pad[4];
}
SKV_HD uint32_t rm_get_obs_cnt(const lantern_hola_fas::LanternHolaLayerStats& st) noexcept {
    return st.pad[5];
}

SKV_HD void rm_set_config(
    lantern_hola_fas::LanternHolaLayerStats& st,
    float q_lr,
    float target_p_hi) noexcept
{
    st.pad[0] = skv_f32_to_u32(0.0f);
    st.pad[1] = skv_f32_to_u32(q_lr);
    st.pad[2] = skv_f32_to_u32(target_p_hi);
    st.pad[3] = skv_f32_to_u32(0.0f);
    st.pad[4] = 0u;
    st.pad[5] = 0u;
    st.pad[6] = 0u;
}

// Preserves boot config words pad[1] (q_lr) and pad[2] (target_p_hi), matching how
// lhf_bump_epoch_kernel preserves st->alpha_q8 across epoch resets.
SKV_HD void rm_reset_epoch_state(lantern_hola_fas::LanternHolaLayerStats& st) noexcept {
    st.pad[0] = 0u;
    st.pad[3] = 0u;
    st.pad[4] = 0u;
    st.pad[5] = 0u;
}

SKV_HD bool rm_quantile_enabled(const lantern_hola_fas::LanternHolaLayerStats& st) noexcept {
    const float lr = rm_get_q_lr(st);
    const float p  = rm_get_target_p_hi(st);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return isfinite(lr) && isfinite(p) && lr > 0.0f && p > 0.0f && p < 1.0f;
#else
    return std::isfinite(lr) && std::isfinite(p) && lr > 0.0f && p > 0.0f && p < 1.0f;
#endif
}

// Online Robbins-Monro quantile controller targeting exact P(psi >= q_tau) == target_p_hi
// even on heavy-tailed surprise distributions where Gaussian mean + 3.5*sigma mis-calibrates.
// Uses scale-invariant log-space step bounded to +/-0.5 so convergence spans orders of
// magnitude cleanly while keeping E[d log(q_tau)] = lr * (P(psi >= q_tau) - target_p_hi).
SKV_HD bool rm_quantile_observe_and_classify(
    lantern_hola_fas::LanternHolaLayerStats& st,
    float psi_raw,
    uint32_t warmup_min,
    float tau_floor) noexcept
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const bool fin = isfinite(psi_raw);
#else
    const bool fin = std::isfinite(psi_raw);
#endif
    if (!fin) return false;
    const float psi = (psi_raw > 0.0f) ? psi_raw : 0.0f;
    if (psi > st.last_psi_max) st.last_psi_max = psi;

    const float eff_floor = (tau_floor > 0.0f) ? tau_floor : kDefaultTauFloor;
    const float q_lr = rm_get_q_lr(st);
    const float target_p = rm_get_target_p_hi(st);
    float q_tau = rm_get_q_tau(st);
    float q_ema = rm_get_q_ema_mean(st);
    uint32_t pin_hits = rm_get_pin_hits(st);
    uint32_t obs = rm_get_obs_cnt(st);
    const uint32_t eff_warmup = (warmup_min > 0u) ? warmup_min : 1u;

    bool is_needle = false;
    if (obs < eff_warmup) {
        const float n_f = static_cast<float>(obs + 1u);
        q_ema = (obs == 0u) ? psi : (q_ema + (psi - q_ema) / n_f);
        q_tau = (q_ema > eff_floor) ? q_ema : eff_floor;
    } else {
        if (!(q_tau >= eff_floor)) q_tau = (q_ema > eff_floor) ? q_ema : eff_floor;
        q_ema = q_ema + 0.01f * (psi - q_ema);
        is_needle = (psi >= q_tau);
        if (is_needle && pin_hits < 0xFFFFFFFFu) ++pin_hits;
        const float dir = (is_needle ? 1.0f : 0.0f) - target_p;
        float delta_log = q_lr * dir;
        if (delta_log > 0.5f) delta_log = 0.5f;
        if (delta_log < -0.5f) delta_log = -0.5f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const float next_tau = q_tau * expf(delta_log);
#else
        const float next_tau = q_tau * std::exp(delta_log);
#endif
        q_tau = (next_tau > eff_floor) ? next_tau : eff_floor;
    }
    if (obs < 0xFFFFFFFFu) ++obs;

    st.tau_pin = q_tau;
    st.count = obs;
    st.mean = q_ema;
    st.pad[0] = skv_f32_to_u32(q_tau);
    st.pad[3] = skv_f32_to_u32(q_ema);
    st.pad[4] = pin_hits;
    st.pad[5] = obs;
    return is_needle;
}

// ----------------------------------------------------------------------------
// Policy Config & Exact Integer HBM2 Budget Report (visible to both host and
// device passes so NemoChonkEngine class layout stays identical across passes!)
// ----------------------------------------------------------------------------
struct SurpriseKVConfig {
    double           p_hi = 0.0;
    uint64_t         p_hi_num = 0;               // optional exact rational numerator (e.g. 1)
    uint64_t         p_hi_den = 0;               // optional exact rational denominator (e.g. 50)
    double           p_max_conservative = 0.07;
    uint32_t         num_layers = 8u;
    uint64_t         max_tokens = 6000000ULL;
    uint64_t         b_lo_bytes = 240ULL;        // K4V2
    uint64_t         b_mid_bytes = 304ULL;       // K4V4
    uint64_t         b_hi_bytes = 576ULL;        // K8V8
    uint64_t         b_idx_bytes = 72ULL;        // INT4 DSA index
    uint64_t         hbm2_cap_bytes = kProViiHbm2CapBytes;
    bool             residual_replacement_mode = true; // false = physical dual-storage (fails at p05!)
    double           r_crit = 0.0;
    float            quantile_lr = kDefaultQuantileLr;
    std::string      policy_payload_sha256;
    std::vector<int> layer_indices;
    std::vector<int> nefon_sublayer_indices;
    std::vector<int> preceding_gdp_block_indices;
    bool             loaded = false;
    bool             enabled = false;

    SidePoolStorageMode storage_mode() const noexcept {
        return residual_replacement_mode
            ? SidePoolStorageMode::ResidualDelta336B
            : SidePoolStorageMode::DualAdditive576B;
    }
    void set_storage_mode(SidePoolStorageMode mode) noexcept {
        residual_replacement_mode = (mode == SidePoolStorageMode::ResidualDelta336B);
    }
    uint64_t promoted_bytes_per_slot(
        uint64_t index_overhead_bytes_per_slot = kDefaultSidePoolIndexBytesPerSlot) const noexcept {
        return side_pool_bytes_per_slot(storage_mode(), b_lo_bytes, b_hi_bytes, index_overhead_bytes_per_slot);
    }
};

struct Hbm2BudgetReport {
    uint64_t            slots_per_layer = 0;
    uint64_t            base_k4v2_bytes = 0;
    uint64_t            upgrade_bytes = 0;
    uint64_t            total_bytes = 0;
    int64_t             headroom_bytes = 0;
    uint64_t            uniform_k4v4_bytes = 0;
    uint64_t            all_k8v8_bytes = 0;
    uint64_t            dual_storage_total_bytes = 0;
    uint64_t            side_pool_index_table_total_bytes = 0;
    SidePoolStorageMode storage_mode = SidePoolStorageMode::ResidualDelta336B;
    bool                fits_hbm2 = false;
    bool                dual_storage_fits_hbm2 = false;
    bool                uniform_k4v4_rejected = false;
    bool                all_k8v8_rejected = false;
};

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

// ----------------------------------------------------------------------------
// Exact Integer HBM2 Budget Proof & Fail-Closed JSON Loader (host-only)
// ----------------------------------------------------------------------------

inline bool is_lower_hex_64(std::string_view s) noexcept {
    if (s.size() != 64u) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline bool parse_exact_rational(std::string_view s, uint64_t& num, uint64_t& den) noexcept {
    const size_t slash = s.find('/');
    if (slash == std::string_view::npos || slash == 0u || slash + 1u >= s.size()) return false;
    auto parse_u64 = [](std::string_view part, uint64_t& out) noexcept -> bool {
        uint64_t v = 0ULL;
        for (char c : part) {
            if (c < '0' || c > '9') return false;
            const uint64_t d = static_cast<uint64_t>(c - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
            v = v * 10ULL + d;
        }
        out = v;
        return true;
    };
    uint64_t n = 0ULL, d = 0ULL;
    if (!parse_u64(s.substr(0u, slash), n) || !parse_u64(s.substr(slash + 1u), d) || d == 0ULL) {
        return false;
    }
    num = n;
    den = d;
    return true;
}

inline bool mul_u128_fits_u64(unsigned __int128 a, unsigned __int128 b, uint64_t& out) noexcept {
    const unsigned __int128 prod = a * b;
    if (b != 0u && prod / b != a) return false;
    if (prod > static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max())) return false;
    out = static_cast<uint64_t>(prod);
    return true;
}

inline bool ceil_fraction_u64(
    uint64_t tokens,
    double p_hi,
    uint64_t p_num,
    uint64_t p_den,
    uint64_t& out_slots) noexcept
{
    if (p_den > 0ULL && p_num > 0ULL) {
        const unsigned __int128 prod = static_cast<unsigned __int128>(tokens) * static_cast<unsigned __int128>(p_num);
        const unsigned __int128 q = (prod + static_cast<unsigned __int128>(p_den) - 1u) / static_cast<unsigned __int128>(p_den);
        if (q > static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max())) return false;
        out_slots = static_cast<uint64_t>(q);
        return true;
    }
    if (!std::isfinite(p_hi) || p_hi <= 0.0) return false;
    const double raw = static_cast<double>(tokens) * p_hi;
    if (!std::isfinite(raw) || raw < 0.0) return false;
    const double nearest = std::round(raw);
    const double val = (std::fabs(raw - nearest) <= 1e-9 * std::max(1.0, nearest)) ? nearest : std::ceil(raw);
    if (val > static_cast<double>(std::numeric_limits<uint64_t>::max())) return false;
    out_slots = static_cast<uint64_t>(val);
    return true;
}

inline bool validate_hbm2_budget_fail_closed(
    const SurpriseKVConfig& cfg,
    std::string& err,
    Hbm2BudgetReport* out_report = nullptr)
{
    err.clear();
    Hbm2BudgetReport rep{};
    rep.storage_mode = cfg.storage_mode();
    auto finish = [&](bool ok) {
        if (out_report != nullptr) *out_report = rep;
        return ok;
    };

    if (cfg.num_layers == 0u || cfg.max_tokens == 0ULL || cfg.hbm2_cap_bytes == 0ULL) {
        err = "num_layers, max_tokens, and hbm2_cap_bytes must be > 0";
        return finish(false);
    }
    if (cfg.b_lo_bytes == 0ULL || cfg.b_hi_bytes < cfg.b_lo_bytes || cfg.b_mid_bytes < cfg.b_lo_bytes) {
        err = "invalid KV row byte sizes (require 0 < b_lo <= b_mid and b_lo <= b_hi)";
        return finish(false);
    }

    const unsigned __int128 L = cfg.num_layers;
    const unsigned __int128 T = cfg.max_tokens;
    const unsigned __int128 LT = L * T;
    if (LT > static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max())) {
        err = "L * T overflows uint64";
        return finish(false);
    }

    uint64_t base_k4v2 = 0ULL;
    uint64_t uniform_k4v4 = 0ULL;
    uint64_t all_k8v8 = 0ULL;
    if (!mul_u128_fits_u64(LT, static_cast<unsigned __int128>(cfg.b_lo_bytes) + cfg.b_idx_bytes, base_k4v2) ||
        !mul_u128_fits_u64(LT, static_cast<unsigned __int128>(cfg.b_mid_bytes) + cfg.b_idx_bytes, uniform_k4v4) ||
        !mul_u128_fits_u64(LT, static_cast<unsigned __int128>(cfg.b_hi_bytes) + cfg.b_idx_bytes, all_k8v8)) {
        err = "byte budget multiplication overflows uint64";
        return finish(false);
    }
    rep.base_k4v2_bytes = base_k4v2;
    rep.uniform_k4v4_bytes = uniform_k4v4;
    rep.all_k8v8_bytes = all_k8v8;
    rep.uniform_k4v4_rejected = (uniform_k4v4 > cfg.hbm2_cap_bytes);
    rep.all_k8v8_rejected = (all_k8v8 > cfg.hbm2_cap_bytes);

    if (base_k4v2 > cfg.hbm2_cap_bytes) {
        err = "base row layout (" + std::to_string(base_k4v2) + " B) exceeds HBM2 cap (" +
              std::to_string(cfg.hbm2_cap_bytes) + " B) — rejects Uniform K4V4/K8V8";
        return finish(false);
    }
    if (!std::isfinite(cfg.p_hi) || !std::isfinite(cfg.p_max_conservative) ||
        cfg.p_hi <= 0.0 || cfg.p_max_conservative <= 0.0) {
        err = "p_hi and p_max_conservative must be finite and > 0";
        return finish(false);
    }
    if (cfg.p_hi > cfg.p_max_conservative + 1e-12) {
        err = "p_hi exceeds p_max_conservative (" + std::to_string(cfg.p_max_conservative) + ")";
        return finish(false);
    }

    uint64_t slots_per_layer = 0ULL;
    if (!ceil_fraction_u64(cfg.max_tokens, cfg.p_hi, cfg.p_hi_num, cfg.p_hi_den, slots_per_layer)) {
        err = "failed computing integer side-pool slot count";
        return finish(false);
    }
    rep.slots_per_layer = slots_per_layer;

    uint64_t total_slots = 0ULL;
    uint64_t residual_upgrade = 0ULL;
    uint64_t dual_upgrade = 0ULL;
    uint64_t idx_table = 0ULL;
    if (!mul_u128_fits_u64(L, slots_per_layer, total_slots) ||
        !mul_u128_fits_u64(total_slots, cfg.b_hi_bytes - cfg.b_lo_bytes, residual_upgrade) ||
        !mul_u128_fits_u64(total_slots, cfg.b_hi_bytes + 4ULL, dual_upgrade) ||
        !mul_u128_fits_u64(total_slots, 4ULL, idx_table)) {
        err = "side-pool byte multiplication overflows uint64";
        return finish(false);
    }
    if (base_k4v2 > std::numeric_limits<uint64_t>::max() - dual_upgrade) {
        err = "dual-storage total overflows uint64";
        return finish(false);
    }
    const uint64_t dual_total = base_k4v2 + dual_upgrade;
    const uint64_t upgrade = cfg.residual_replacement_mode ? residual_upgrade : dual_upgrade;
    if (base_k4v2 > std::numeric_limits<uint64_t>::max() - upgrade) {
        err = "total byte budget overflows uint64";
        return finish(false);
    }
    const uint64_t total = base_k4v2 + upgrade;

    rep.upgrade_bytes = upgrade;
    rep.total_bytes = total;
    rep.dual_storage_total_bytes = dual_total;
    rep.side_pool_index_table_total_bytes = idx_table;
    rep.dual_storage_fits_hbm2 = (dual_total <= cfg.hbm2_cap_bytes);
    rep.fits_hbm2 = (total <= cfg.hbm2_cap_bytes);

    if (cfg.hbm2_cap_bytes >= total) {
        const uint64_t diff = cfg.hbm2_cap_bytes - total;
        rep.headroom_bytes = (diff <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            ? static_cast<int64_t>(diff) : std::numeric_limits<int64_t>::max();
    } else {
        const uint64_t over = total - cfg.hbm2_cap_bytes;
        rep.headroom_bytes = (over <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            ? -static_cast<int64_t>(over) : std::numeric_limits<int64_t>::min();
    }

    if (!rep.fits_hbm2) {
        err = std::string(cfg.residual_replacement_mode ? "residual" : "physical dual-storage") +
              " layout exceeds HBM2 cap: " + std::to_string(total) + " B > " +
              std::to_string(cfg.hbm2_cap_bytes) + " B";
        return finish(false);
    }
    return finish(true);
}

namespace detail {

inline bool read_u64(const nlohmann::json& obj, const char* key, uint64_t& out, std::string& err) {
    if (!obj.contains(key) ||
        (!obj[key].is_number_unsigned() && !obj[key].is_number_integer()) ||
        obj[key].is_boolean()) {
        err = std::string("field '") + key + "' must be an unsigned integer";
        return false;
    }
    if (obj[key].is_number_integer() && obj[key].get<int64_t>() < 0) {
        err = std::string("field '") + key + "' must be non-negative";
        return false;
    }
    out = obj[key].get<uint64_t>();
    return true;
}

inline bool read_f64(const nlohmann::json& obj, const char* key, double& out, std::string& err) {
    if (!obj.contains(key) || !obj[key].is_number() || obj[key].is_boolean()) {
        err = std::string("field '") + key + "' must be a finite number";
        return false;
    }
    const double v = obj[key].get<double>();
    if (!std::isfinite(v)) {
        err = std::string("field '") + key + "' must be finite";
        return false;
    }
    out = v;
    return true;
}

inline bool read_int_vec_exact(
    const nlohmann::json& obj,
    const char* key,
    const std::vector<int>& expected,
    std::vector<int>& out,
    std::string& err)
{
    if (!obj.contains(key) || !obj[key].is_array()) {
        err = std::string("field '") + key + "' must be an array";
        return false;
    }
    out.clear();
    for (const auto& el : obj[key]) {
        if (!el.is_number_integer() || el.is_boolean()) {
            err = std::string("field '") + key + "' elements must be integers";
            return false;
        }
        out.push_back(el.get<int>());
    }
    if (out != expected) {
        err = std::string("field '") + key + "' does not match Core v7.5-S geometry";
        return false;
    }
    return true;
}

} // namespace detail

inline bool parse_surprise_kv_policy_json(
    const std::string& json_text,
    SurpriseKVConfig& out,
    std::string& err,
    Hbm2BudgetReport* out_report = nullptr,
    bool residual_replacement_mode = true)
{
    out = SurpriseKVConfig{};
    err.clear();

    const nlohmann::json j = nlohmann::json::parse(json_text, /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (j.is_discarded() || !j.is_object()) {
        err = "invalid JSON or root is not an object";
        return false;
    }

    if (!j.contains("schema_version") || !j["schema_version"].is_string() ||
        j["schema_version"].get<std::string>() != "surprise_kv_policy_v1") {
        err = "unsupported schema_version (expected 'surprise_kv_policy_v1')";
        return false;
    }
    if (!j.contains("verdict") || !j["verdict"].is_string() ||
        j["verdict"].get<std::string>() != "GO") {
        err = "policy verdict must be 'GO'";
        return false;
    }

    SurpriseKVConfig cfg{};
    cfg.residual_replacement_mode = residual_replacement_mode;
    if (!j.contains("policy_payload_sha256") || !j["policy_payload_sha256"].is_string() ||
        !is_lower_hex_64(j["policy_payload_sha256"].get<std::string>())) {
        err = "policy_payload_sha256 must be 64 lowercase hex characters";
        return false;
    }
    cfg.policy_payload_sha256 = j["policy_payload_sha256"].get<std::string>();

    // Validate exact W87-T3 32-bit meta_l layout (1 + 9 + 1 + 3 + 18 == 32).
    if (!j.contains("meta_l_bitfield") || !j["meta_l_bitfield"].is_object()) {
        err = "missing meta_l_bitfield object";
        return false;
    }
    const auto& ml = j["meta_l_bitfield"];
    uint64_t total_bits = 0, b_ref = 0, b_step = 0, b_pin = 0, b_fas = 0, b_ep = 0, pin_bit = 0;
    if (!detail::read_u64(ml, "total_bits", total_bits, err) || total_bits != 32ULL) {
        if (err.empty()) err = "meta_l_bitfield.total_bits must be 32";
        return false;
    }
    if (!ml.contains("ref_bit") || !ml.contains("step_stamp") || !ml.contains("hola_pin") ||
        !ml.contains("fas_q3") || !ml.contains("epoch") ||
        !detail::read_u64(ml["ref_bit"], "bits", b_ref, err) ||
        !detail::read_u64(ml["step_stamp"], "bits", b_step, err) ||
        !detail::read_u64(ml["hola_pin"], "bits", b_pin, err) ||
        !detail::read_u64(ml["fas_q3"], "bits", b_fas, err) ||
        !detail::read_u64(ml["epoch"], "bits", b_ep, err) ||
        !detail::read_u64(ml["hola_pin"], "bit", pin_bit, err)) {
        if (err.empty()) err = "missing meta_l_bitfield subfield";
        return false;
    }
    if (b_ref != 1ULL || b_step != 9ULL || b_pin != 1ULL || b_fas != 3ULL || b_ep != 18ULL ||
        (b_ref + b_step + b_pin + b_fas + b_ep) != 32ULL) {
        err = "meta_l_bitfield widths must match 1+9+1+3+18=32";
        return false;
    }
    if (pin_bit != kMetaHolaPinBit) {
        err = "meta_l_bitfield.hola_pin.bit must be 10 (W87-T3 kMetaPinShift)";
        return false;
    }
    if (!ml["hola_pin"].contains("word_mask") || !ml["hola_pin"]["word_mask"].is_string() ||
        ml["hola_pin"]["word_mask"].get<std::string>() != "0x00000400") {
        err = "meta_l_bitfield.hola_pin.word_mask must be '0x00000400'";
        return false;
    }

    // Validate Core v7.5-S geometry (8 NoPE-DSA layers).
    if (!j.contains("model_geometry") || !j["model_geometry"].is_object()) {
        err = "missing model_geometry object";
        return false;
    }
    const auto& mg = j["model_geometry"];
    uint64_t n_dsa = 0;
    if (!detail::read_u64(mg, "num_dsa_layers", n_dsa, err) || n_dsa != 8ULL) {
        if (err.empty()) err = "model_geometry.num_dsa_layers must be 8";
        return false;
    }
    if (!detail::read_int_vec_exact(mg, "layer_indices", {3, 7, 12, 17, 22, 27, 32, 36}, cfg.layer_indices, err) ||
        !detail::read_int_vec_exact(mg, "nefon_sublayer_indices", {5, 12, 21, 30, 39, 48, 57, 64}, cfg.nefon_sublayer_indices, err) ||
        !detail::read_int_vec_exact(mg, "preceding_gdp_block_indices", {2, 6, 11, 16, 21, 26, 31, 35}, cfg.preceding_gdp_block_indices, err)) {
        return false;
    }

    // Validate Pareto dominance and synthetic needle MSE gates.
    if (!j.contains("pareto_dominance_gate") || !j["pareto_dominance_gate"].is_object() ||
        !j["pareto_dominance_gate"].contains("evaluation") ||
        !j["pareto_dominance_gate"]["evaluation"].is_object() ||
        !j["pareto_dominance_gate"]["evaluation"].contains("pareto_dominant") ||
        !j["pareto_dominance_gate"]["evaluation"]["pareto_dominant"].is_boolean() ||
        !j["pareto_dominance_gate"]["evaluation"]["pareto_dominant"].get<bool>()) {
        err = "pareto_dominance_gate.evaluation.pareto_dominant must be true";
        return false;
    }
    if (j["pareto_dominance_gate"]["evaluation"].contains("r_crit") &&
        j["pareto_dominance_gate"]["evaluation"]["r_crit"].is_number()) {
        cfg.r_crit = j["pareto_dominance_gate"]["evaluation"]["r_crit"].get<double>();
    }
    if (!j.contains("synthetic_needle_mse_check") || !j["synthetic_needle_mse_check"].is_object() ||
        !j["synthetic_needle_mse_check"].contains("passes_needle_mse_gate") ||
        !j["synthetic_needle_mse_check"]["passes_needle_mse_gate"].is_boolean() ||
        !j["synthetic_needle_mse_check"]["passes_needle_mse_gate"].get<bool>()) {
        err = "synthetic_needle_mse_check.passes_needle_mse_gate must be true";
        return false;
    }

    // Validate exact integer HBM2 budget proof and 0 B base-row bloat.
    if (!j.contains("hbm2_budget_proof") || !j["hbm2_budget_proof"].is_object()) {
        err = "missing hbm2_budget_proof object";
        return false;
    }
    const auto& bp = j["hbm2_budget_proof"];
    uint64_t num_layers_u64 = 0ULL;
    if (!detail::read_u64(bp, "num_layers", num_layers_u64, err) ||
        num_layers_u64 != n_dsa ||
        !detail::read_u64(bp, "max_tokens", cfg.max_tokens, err) ||
        !detail::read_u64(bp, "b_lo_k4v2_bytes", cfg.b_lo_bytes, err) ||
        !detail::read_u64(bp, "b_mid_k4v4_bytes", cfg.b_mid_bytes, err) ||
        !detail::read_u64(bp, "b_hi_k8v8_bytes", cfg.b_hi_bytes, err) ||
        !detail::read_u64(bp, "b_idx_int4_bytes", cfg.b_idx_bytes, err) ||
        !detail::read_u64(bp, "hbm2_cap_bytes", cfg.hbm2_cap_bytes, err) ||
        !detail::read_f64(bp, "p_hi", cfg.p_hi, err) ||
        !detail::read_f64(bp, "p_max_conservative", cfg.p_max_conservative, err)) {
        if (err.empty()) err = "hbm2_budget_proof.num_layers mismatch";
        return false;
    }
    cfg.num_layers = static_cast<uint32_t>(num_layers_u64);
    if (cfg.p_max_conservative > 0.07 + 1e-12) {
        err = "hbm2_budget_proof.p_max_conservative exceeds 0.07";
        return false;
    }
    if (bp.contains("p_hi_exact_rational") && bp["p_hi_exact_rational"].is_string()) {
        uint64_t rnum = 0ULL, rden = 0ULL;
        if (!parse_exact_rational(bp["p_hi_exact_rational"].get<std::string>(), rnum, rden)) {
            err = "invalid p_hi_exact_rational";
            return false;
        }
        const double rval = static_cast<double>(rnum) / static_cast<double>(rden);
        if (std::fabs(rval - cfg.p_hi) > 1e-12) {
            err = "p_hi_exact_rational disagrees with p_hi";
            return false;
        }
        cfg.p_hi_num = rnum;
        cfg.p_hi_den = rden;
    }

    if (!bp.contains("side_pool_layout") || !bp["side_pool_layout"].is_object()) {
        err = "missing hbm2_budget_proof.side_pool_layout object";
        return false;
    }
    const auto& spl = bp["side_pool_layout"];
    uint64_t bloat = 1ULL, base_stride = 0ULL;
    if (!detail::read_u64(spl, "base_row_stride_bloat_bytes", bloat, err) || bloat != 0ULL) {
        if (err.empty()) err = "side_pool_layout.base_row_stride_bloat_bytes must be 0";
        return false;
    }
    if (!detail::read_u64(spl, "base_row_stride_bytes", base_stride, err) || base_stride != cfg.b_lo_bytes) {
        if (err.empty()) err = "side_pool_layout.base_row_stride_bytes must equal b_lo_k4v2_bytes";
        return false;
    }
    if (!bp.contains("uniform_k4v4_fail_closed_rejected") ||
        !bp["uniform_k4v4_fail_closed_rejected"].is_boolean() ||
        !bp["uniform_k4v4_fail_closed_rejected"].get<bool>()) {
        err = "uniform_k4v4_fail_closed_rejected must be true";
        return false;
    }
    if (!bp.contains("all_k8v8_fits_hbm2") || !bp["all_k8v8_fits_hbm2"].is_boolean() ||
        bp["all_k8v8_fits_hbm2"].get<bool>()) {
        err = "all_k8v8_fits_hbm2 must be false";
        return false;
    }
    if (!bp.contains("fits_hbm2") || !bp["fits_hbm2"].is_boolean() || !bp["fits_hbm2"].get<bool>()) {
        err = "hbm2_budget_proof.fits_hbm2 must be true";
        return false;
    }

    Hbm2BudgetReport rep{};
    if (!validate_hbm2_budget_fail_closed(cfg, err, &rep)) {
        if (out_report != nullptr) *out_report = rep;
        return false;
    }

    uint64_t j_total = 0ULL, j_dual = 0ULL, j_k4v4 = 0ULL, j_k8v8 = 0ULL;
    if (detail::read_u64(bp, "total_bytes", j_total, err) &&
        detail::read_u64(bp, "uniform_k4v4_bytes", j_k4v4, err) &&
        detail::read_u64(bp, "all_k8v8_bytes", j_k8v8, err) &&
        detail::read_u64(spl, "physical_dual_storage_total_bytes", j_dual, err)) {
        if (residual_replacement_mode && rep.total_bytes != j_total) {
            err = "computed Y1 total_bytes disagrees with policy JSON";
            return false;
        }
        if (rep.uniform_k4v4_bytes != j_k4v4 || rep.all_k8v8_bytes != j_k8v8 ||
            rep.dual_storage_total_bytes != j_dual) {
            err = "computed reference HBM2 byte totals disagree with policy JSON";
            return false;
        }
    } else {
        return false;
    }

    cfg.loaded = true;
    cfg.enabled = true;
    out = std::move(cfg);
    if (out_report != nullptr) *out_report = rep;
    return true;
}

inline bool load_surprise_kv_policy_json(
    const std::string& path,
    SurpriseKVConfig& out,
    std::string& err,
    Hbm2BudgetReport* out_report = nullptr,
    bool residual_replacement_mode = true)
{
    out = SurpriseKVConfig{};
    err.clear();
    if (path.empty()) {
        err = "empty policy path";
        return false;
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "cannot open policy file '" + path + "'";
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!ifs.good() && !ifs.eof()) {
        err = "failed reading policy file '" + path + "'";
        return false;
    }
    return parse_surprise_kv_policy_json(oss.str(), out, err, out_report, residual_replacement_mode);
}

// ----------------------------------------------------------------------------
// Open-addressed compact (row_idx -> side_slot) index with 0 B base-row bloat
// and fast-path bypass whenever meta_l[10] (`hola_pin`) == 0.
// ----------------------------------------------------------------------------
class SidePoolIndex {
public:
    struct Entry {
        uint32_t row_idx = kNoSideSlot;
        uint32_t side_slot = kNoSideSlot;
    };

    SidePoolIndex() = default;

    explicit SidePoolIndex(size_t max_slots) {
        init(max_slots);
    }

    void init(size_t max_slots) {
        size_t cap = 16u;
        const size_t target = (max_slots == 0u) ? 16u : (max_slots * 2u);
        while (cap < target) cap <<= 1u;
        table_.assign(cap, Entry{});
        mask_ = cap - 1u;
        size_ = 0u;
    }

    void clear() noexcept {
        for (auto& e : table_) {
            e.row_idx = kNoSideSlot;
            e.side_slot = kNoSideSlot;
        }
        std::fill(keys_pod_.begin(), keys_pod_.end(), kEmptyRowKey);
        std::fill(slots_pod_.begin(), slots_pod_.end(), kInvalidSlot);
        std::fill(slot_to_row_.begin(), slot_to_row_.end(), kEmptyRowKey);
        size_ = 0u;
        ring_count_ = 0u;
        ring_cursor_ = 0u;
        evictions_ = 0u;
    }

    static bool has_hola_pin(uint32_t meta_l) noexcept {
        return meta_is_hola_pinned(meta_l);
    }

    static bool has_k8v8_resident(uint32_t meta_l) noexcept {
        return meta_is_k8v8_resident(meta_l);
    }

    // Configures optional tombstone-free FIFO ring eviction over `pool_capacity` slots.
    // Eviction clears ONLY meta_l[11] (k8v8_resident) — NEVER meta_l[10] (Lantern hola_pin).
    void configure_ring(
        uint32_t pool_capacity,
        uint32_t base_row_bytes = kBaseK4V2Bytes,
        uint32_t side_row_bytes = kPromotedK8V8Bytes)
    {
        init(pool_capacity);
        pool_capacity_ = pool_capacity;
        base_row_bytes_ = base_row_bytes;
        side_row_bytes_ = side_row_bytes;
        ring_count_ = 0u;
        ring_cursor_ = 0u;
        evictions_ = 0u;
        if (pool_capacity_ == 0u) {
            keys_pod_.clear();
            slots_pod_.clear();
            slot_to_row_.clear();
        } else {
            keys_pod_.assign(table_.size(), kEmptyRowKey);
            slots_pod_.assign(table_.size(), kInvalidSlot);
            slot_to_row_.assign(pool_capacity_, kEmptyRowKey);
        }
    }

    uint32_t ring_capacity() const noexcept { return pool_capacity_; }
    uint64_t eviction_count() const noexcept { return evictions_; }
    uint64_t side_pool_byte_offset(uint32_t slot) const noexcept {
        return static_cast<uint64_t>(slot) * static_cast<uint64_t>(side_row_bytes_);
    }
    uint32_t row_at_slot(uint32_t slot) const noexcept {
        return (slot < ring_count_) ? slot_to_row_[slot] : kEmptyRowKey;
    }
    SidePoolDeviceView device_view() const noexcept {
        if (keys_pod_.empty() || slots_pod_.empty()) {
            return SidePoolDeviceView{};
        }
        return SidePoolDeviceView{keys_pod_.data(), slots_pod_.data(), static_cast<uint32_t>(mask_)};
    }

    bool insert(uint32_t row_idx, uint32_t side_slot) noexcept {
        if (table_.empty() || row_idx == kNoSideSlot || side_slot == kNoSideSlot) return false;
        size_t idx = hash_row(row_idx) & mask_;
        for (size_t probe = 0u; probe < table_.size(); ++probe) {
            auto& e = table_[idx];
            if (e.row_idx == row_idx) {
                e.side_slot = side_slot;
                if (!keys_pod_.empty()) slots_pod_[idx] = side_slot;
                return true;
            }
            if (e.row_idx == kNoSideSlot) {
                if ((size_ + 1u) * 2u > table_.size()) return false; // keep load <= 0.5
                e.row_idx = row_idx;
                e.side_slot = side_slot;
                if (!keys_pod_.empty()) {
                    keys_pod_[idx] = row_idx;
                    slots_pod_[idx] = side_slot;
                }
                ++size_;
                return true;
            }
            idx = (idx + 1u) & mask_;
        }
        return false;
    }

    uint32_t lookup(uint32_t row_idx) const noexcept {
        if (table_.empty() || row_idx == kNoSideSlot) return kNoSideSlot;
        size_t idx = hash_row(row_idx) & mask_;
        for (size_t probe = 0u; probe < table_.size(); ++probe) {
            const auto& e = table_[idx];
            if (e.row_idx == row_idx) return e.side_slot;
            if (e.row_idx == kNoSideSlot) return kNoSideSlot;
            idx = (idx + 1u) & mask_;
        }
        return kNoSideSlot;
    }

    uint32_t lookup_guarded(uint32_t row_idx, uint32_t meta_l) const noexcept {
        if (!has_hola_pin(meta_l)) return kNoSideSlot;
        return lookup(row_idx);
    }

    // Dedicated meta_l[11] k8v8_resident guarded fast-path (e8fda8a P1-8):
    // rejects non-K8V8-resident rows without conflating meta_l[10] hola_pin.
    uint32_t lookup_k8v8_guarded(uint32_t row_idx, uint32_t meta_l) const noexcept {
        if (!has_k8v8_resident(meta_l) || row_idx > kMaxRowIdx) return kNoSideSlot;
        return lookup(row_idx);
    }

    // Inserts or promotes `row_idx` into a contiguous K8V8 pool slot.
    // On ring eviction, deletes the victim via tombstone-free backward shift,
    // writes `evicted_row_out`, and clears ONLY bit 11 (k8v8_resident) on
    // `evicted_meta_word_opt` — NEVER clearing bit 10 (Lantern hola_pin).
    uint32_t insert_or_promote(
        uint32_t row_idx,
        uint32_t* meta_word_opt = nullptr,
        uint32_t* evicted_row_out = nullptr,
        uint32_t* evicted_meta_word_opt = nullptr) noexcept
    {
        if (pool_capacity_ == 0u || row_idx == kEmptyRowKey || row_idx > kMaxRowIdx) {
            return kInvalidSlot;
        }
        if (evicted_row_out != nullptr) {
            *evicted_row_out = kEmptyRowKey;
        }

        const uint32_t existing = lookup(row_idx);
        if (existing != kNoSideSlot) {
            if (meta_word_opt != nullptr) {
                *meta_word_opt = meta_set_k8v8_resident(*meta_word_opt, true);
            }
            return existing;
        }

        uint32_t slot = kInvalidSlot;
        if (ring_count_ < pool_capacity_) {
            slot = ring_count_++;
        } else {
            slot = ring_cursor_;
            ring_cursor_ = (ring_cursor_ + 1u) % pool_capacity_;
            const uint32_t victim_row = slot_to_row_[slot];
            (void)erase(victim_row);
            ++evictions_;
            if (evicted_row_out != nullptr) {
                *evicted_row_out = victim_row;
            }
            if (evicted_meta_word_opt != nullptr) {
                *evicted_meta_word_opt = meta_set_k8v8_resident(*evicted_meta_word_opt, false);
            }
        }

        slot_to_row_[slot] = row_idx;
        if (!insert(row_idx, slot)) {
            return kInvalidSlot;
        }
        if (meta_word_opt != nullptr) {
            *meta_word_opt = meta_set_k8v8_resident(*meta_word_opt, true);
        }
        return slot;
    }

    // Backward-shift deletion avoids tombstones so probe chains stay short indefinitely.
    bool erase(uint32_t row_idx) noexcept {
        if (table_.empty() || row_idx == kNoSideSlot) return false;
        size_t idx = hash_row(row_idx) & mask_;
        for (size_t probe = 0u; probe < table_.size(); ++probe) {
            if (table_[idx].row_idx == kNoSideSlot) return false;
            if (table_[idx].row_idx == row_idx) break;
            idx = (idx + 1u) & mask_;
            if (probe + 1u == table_.size()) return false;
        }
        size_t hole = idx;
        size_t cur = (hole + 1u) & mask_;
        while (table_[cur].row_idx != kNoSideSlot) {
            const size_t home = hash_row(table_[cur].row_idx) & mask_;
            const bool cur_between = (hole <= cur)
                ? (home > hole && home <= cur)
                : (home > hole || home <= cur);
            if (!cur_between) {
                table_[hole] = table_[cur];
                if (!keys_pod_.empty()) {
                    keys_pod_[hole] = table_[cur].row_idx;
                    slots_pod_[hole] = table_[cur].side_slot;
                }
                hole = cur;
            }
            cur = (cur + 1u) & mask_;
        }
        table_[hole].row_idx = kNoSideSlot;
        table_[hole].side_slot = kNoSideSlot;
        if (!keys_pod_.empty()) {
            keys_pod_[hole] = kEmptyRowKey;
            slots_pod_[hole] = kInvalidSlot;
        }
        --size_;
        return true;
    }

    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return table_.size(); }
    size_t table_bytes() const noexcept { return table_.size() * sizeof(Entry); }

private:
    static uint32_t hash_row(uint32_t x) noexcept {
        return hash_row_idx(x);
    }

    std::vector<Entry>    table_;
    std::vector<uint32_t> keys_pod_;
    std::vector<uint32_t> slots_pod_;
    std::vector<uint32_t> slot_to_row_;
    size_t                mask_ = 0u;
    size_t                size_ = 0u;
    uint32_t              pool_capacity_ = 0u;
    uint32_t              base_row_bytes_ = kBaseK4V2Bytes;
    uint32_t              side_row_bytes_ = kPromotedK8V8Bytes;
    uint32_t              ring_count_ = 0u;
    uint32_t              ring_cursor_ = 0u;
    uint64_t              evictions_ = 0u;
};

#endif // CPU-only policy / SidePoolIndex

} // namespace surprise_kv
} // namespace nemochonk
} // namespace hf
