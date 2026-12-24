#pragma once

// W8-3: NemoChonkEngine Multi-Sequence (B=4/8, M=1) Decode Batch Adapter
//       & Bit-Exact State Equivalence
//
// Bridges W7-25 ContinuousBatchScheduler -> compact POD BatchTokenDispatchTable
// -> 8-slot GDP-H3 state bank (1x FP32 anchor 30.19 MiB + 7x FP16 shadow
// 16.10 MiB = 142.89 MiB @ B=8, M=1, strictly < 211.31 MiB legacy 7-slot FP32
// ring) + 8-layer DSA slot tracking -> per-slot commit & atomic recycle.
//
// Aligned with NemoChonkEngine (`nemochonk_engine.hpp`):
//   - opt_.max_batch_slots  -> kMaxBatchSlots = 8
//   - gdp_ring_slots_       -> kMaxBatchSlots = 8 (1 anchor + 7 shadow @ B=8)
//   - 32 GDP-H3 layers      -> kGdpLayers = 32
//   -  8 DSA layers         -> kDsaLayers = 8
//
// Header-only C++20, stdlib + read-only batch scheduler sibling only.
// Zero heap allocations in decode hot loops.
// 0% GPU dependencies.

#include "nemochonk_batch_scheduler.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace hf::nemochonk::batch_adapter {

// ============================================================================
// Core-v6 Architectural Constants (aligned with NemoChonkEngine & W6-10/W7-25)
// ============================================================================

inline constexpr uint32_t kGdpLayers = batch_pareto::kGdpLayers;       // 32
inline constexpr uint32_t kDsaLayers = 8;                              // 8
inline constexpr uint32_t kMaxBatchSlots = batch_sched::kMaxSlots;     // 8
inline constexpr uint32_t kMaxLiveRequests =
    batch_sched::kMaxSlots + batch_sched::kMaxQueueDepth;              // 72

inline constexpr double kGdpFp32AnchorMiB = batch_pareto::kGdpFp32AnchorMiB;       // 30.19
inline constexpr double kGdpFp16ShadowMiB = batch_pareto::kGdpFp16StateMiB;        // 16.10
inline constexpr double kLegacyGdpRing7SlotMiB = batch_sched::kLegacyGdpRing7SlotMiB; // 211.31

inline constexpr uint32_t kDefaultPrefixStrideTokens = 4096;
inline constexpr uint32_t kDefaultSlotKvStrideTokens = 32768;

static_assert(kGdpLayers == 32, "Core-v6 must have exactly 32 GDP-H3 layers");
static_assert(kDsaLayers == 8, "Core-v6 must have exactly 8 DSA layers");
static_assert(kMaxBatchSlots == 8, "Batch adapter targets B_max = 8");

// ============================================================================
// Portable IEEE-754 Binary32 <-> Binary16 (Round-to-Nearest-Even)
// ============================================================================

inline uint16_t fp32_to_fp16_bits(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;

    // Inf or NaN
    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        // Preserve quiet NaN payload while guaranteeing non-zero mantissa.
        const uint32_t nan_mant = (mant >> 13) | 0x0200u;
        return static_cast<uint16_t>(sign | 0x7C00u | (nan_mant & 0x03FFu));
    }

    // Re-bias exponent from FP32 (127) to FP16 (15).
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;

    // Overflow -> signed Inf
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Subnormal or underflow
    if (new_exp <= 0) {
        if (new_exp < -10) {
            // Smaller than half of smallest FP16 subnormal -> signed zero.
            return static_cast<uint16_t>(sign);
        }
        // Restore implicit leading 1 bit.
        const uint32_t sig = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp); // in [14..24]
        uint32_t sub = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        // Round-to-nearest-even.
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }

    // Normal FP16 number: round 23-bit mantissa down to 10 bits (RNE).
    uint32_t fp16_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (fp16_mant & 1u) != 0u)) {
        ++fp16_mant;
        if (fp16_mant == 0x0400u) {
            // Mantissa overflow carries into exponent.
            fp16_mant = 0u;
            const int32_t rounded_exp = new_exp + 1;
            if (rounded_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
            return static_cast<uint16_t>(
                sign | (static_cast<uint32_t>(rounded_exp) << 10));
        }
    }
    return static_cast<uint16_t>(
        sign | (static_cast<uint32_t>(new_exp) << 10) | fp16_mant);
}

inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        // Normalize FP16 subnormal into FP32 normal (smallest subnormal 0x0001 -> 2^-24).
        uint32_t m = mant;
        int32_t e = 0;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        const uint32_t fp32_exp = static_cast<uint32_t>(127 - 15 + 1 + e);
        return std::bit_cast<float>(sign | (fp32_exp << 23) | (m << 13));
    }

    if (exp == 31u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign | 0x7F800000u);
        }
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));
    }

    const uint32_t fp32_exp = exp + (127u - 15u);
    return std::bit_cast<float>(sign | (fp32_exp << 23) | (mant << 13));
}

// ============================================================================
// BatchTokenDispatchTable: Compact POD Device-Uploadable Descriptor (<= 256 B)
// ============================================================================

struct BatchTokenDispatchTable {
    uint32_t active_b;
    uint32_t verify_m;
    uint32_t total_tokens;
    int32_t token_ids[kMaxBatchSlots];
    uint32_t kv_positions[kMaxBatchSlots];
    uint8_t gdp_slot_idx[kMaxBatchSlots];
    uint8_t is_fp32_anchor[kMaxBatchSlots];
    uint32_t dsa_kv_base_offset[kMaxBatchSlots];
    uint32_t logit_row_out[kMaxBatchSlots];
};

static_assert(std::is_trivially_copyable_v<BatchTokenDispatchTable>,
              "BatchTokenDispatchTable must be trivially copyable POD");
static_assert(std::is_standard_layout_v<BatchTokenDispatchTable>,
              "BatchTokenDispatchTable must be standard layout");
static_assert(sizeof(BatchTokenDispatchTable) <= 256,
              "BatchTokenDispatchTable must fit in <= 256 bytes");

// Builds a BatchTokenDispatchTable directly from a ContinuousBatchScheduler step plan.
inline BatchTokenDispatchTable build_dispatch_table(
    const batch_sched::BatchDecodeStepPlan& plan,
    const std::array<int32_t, kMaxBatchSlots>& token_ids,
    const std::array<uint32_t, kMaxBatchSlots>& dsa_kv_base_offsets,
    bool stream0_fp32_anchor = true) noexcept
{
    BatchTokenDispatchTable tbl{};
    if (!plan.valid || plan.active_count == 0) {
        return tbl;
    }

    const uint32_t b = std::min<uint32_t>(plan.active_count, kMaxBatchSlots);
    const uint32_t m = plan.verify_m;
    tbl.active_b = b;
    tbl.verify_m = m;
    tbl.total_tokens = b * m;

    for (uint32_t i = 0; i < b; ++i) {
        const uint8_t gdp_slot = plan.gdp_slot_indices[i];
        tbl.token_ids[i] = token_ids[i];
        tbl.kv_positions[i] = plan.seq_positions[i];
        tbl.gdp_slot_idx[i] = gdp_slot;
        tbl.is_fp32_anchor[i] = (stream0_fp32_anchor && gdp_slot == 0u) ? 1u : 0u;
        tbl.dsa_kv_base_offset[i] = dsa_kv_base_offsets[i];
        tbl.logit_row_out[i] = i * m;
    }
    return tbl;
}

// Overload with automatic disjoint per-slot DSA KV base offsets.
inline BatchTokenDispatchTable build_dispatch_table(
    const batch_sched::BatchDecodeStepPlan& plan,
    const std::array<int32_t, kMaxBatchSlots>& token_ids,
    uint32_t slot_kv_stride = kDefaultSlotKvStrideTokens,
    bool stream0_fp32_anchor = true) noexcept
{
    std::array<uint32_t, kMaxBatchSlots> bases{};
    const uint32_t b = std::min<uint32_t>(plan.active_count, kMaxBatchSlots);
    for (uint32_t i = 0; i < b; ++i) {
        bases[i] = static_cast<uint32_t>(plan.gdp_slot_indices[i]) * slot_kv_stride;
    }
    return build_dispatch_table(plan, token_ids, bases, stream0_fp32_anchor);
}

// Validates structural and slot-disjointness invariants of a dispatch table.
inline bool validate_dispatch_table(const BatchTokenDispatchTable& tbl) noexcept {
    if (tbl.active_b > kMaxBatchSlots) {
        return false;
    }
    if (tbl.total_tokens != tbl.active_b * tbl.verify_m) {
        return false;
    }
    if (tbl.active_b == 0) {
        return true;
    }
    if (tbl.verify_m == 0) {
        return false;
    }

    std::array<bool, kMaxBatchSlots> seen_gdp{};
    for (uint32_t i = 0; i < tbl.active_b; ++i) {
        const uint8_t slot = tbl.gdp_slot_idx[i];
        if (slot >= kMaxBatchSlots || seen_gdp[slot]) {
            return false;
        }
        seen_gdp[slot] = true;

        if (tbl.is_fp32_anchor[i] > 1u) {
            return false;
        }
        if (tbl.logit_row_out[i] >= tbl.total_tokens) {
            return false;
        }
        for (uint32_t j = i + 1; j < tbl.active_b; ++j) {
            if (tbl.logit_row_out[i] == tbl.logit_row_out[j]) {
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// BatchGdpStateBank: 8-Slot GDP-H3 Recurrent State Bank (1x FP32 + 7x FP16)
// ============================================================================

struct GdpSlotDriftMetrics {
    uint64_t owner_request_id = 0;
    uint64_t step_count = 0;
    uint64_t recycle_count = 0;
    uint64_t epoch = 0;
    double max_abs_drift = 0.0;
    double last_step_max_abs_drift = 0.0;
    double sum_sq_drift = 0.0;
    uint64_t drift_samples = 0;
    bool is_fp32_anchor = false;
    bool occupied = false;

    double rms_drift() const noexcept {
        return (drift_samples > 0)
                   ? std::sqrt(sum_sq_drift / static_cast<double>(drift_samples))
                   : 0.0;
    }
};

// Models the exact 8-slot GDP-H3 bank:
//   - Slot 0: FP32 anchor (30.19 MiB architectural budget when stream0_fp32_anchor=true)
//   - Slots 1..7: FP16 shadow (16.10 MiB each architectural budget)
//   - Total @ B=8, M=1: 142.89 MiB (68.42 MiB saved vs 211.31 MiB 7-slot FP32 ring)
//
// Each slot executes the independent linear recurrence across all NumLayers:
//   S_b[l, i, j] <- alpha * S_b[l, i, j] + k_b[i] * v_b[j]
// Zero cross-slot reads/writes and atomic slot reset on recycle.
template <uint32_t NumLayers = kGdpLayers,
          uint32_t StateDimK = 8,
          uint32_t StateDimV = 8>
class BatchGdpStateBank {
public:
    static constexpr uint32_t kNumLayers = NumLayers;
    static constexpr uint32_t kDimK = StateDimK;
    static constexpr uint32_t kDimV = StateDimV;
    static constexpr uint32_t kLayerElems = StateDimK * StateDimV;
    static constexpr uint32_t kSlotElems = NumLayers * kLayerElems;

    explicit BatchGdpStateBank(bool stream0_fp32_anchor = true,
                               bool track_fp32_reference = true) noexcept
        : stream0_fp32_anchor_(stream0_fp32_anchor),
          track_fp32_reference_(track_fp32_reference)
    {
        reset_all();
    }

    static constexpr double slot_vram_mib(uint8_t slot_idx,
                                          bool stream0_fp32_anchor = true) noexcept {
        if (slot_idx >= kMaxBatchSlots) {
            return 0.0;
        }
        return (stream0_fp32_anchor && slot_idx == 0u)
                   ? kGdpFp32AnchorMiB
                   : kGdpFp16ShadowMiB;
    }

    static constexpr double bank_vram_mib(uint32_t active_b = kMaxBatchSlots,
                                          bool stream0_fp32_anchor = true) noexcept {
        const uint32_t b = (active_b > kMaxBatchSlots) ? kMaxBatchSlots : active_b;
        return batch_pareto::SharedPrefixBatchPlanner::gdp_state_footprint_mib(
            b, stream0_fp32_anchor);
    }

    static constexpr double legacy_ring_savings_mib(
        uint32_t active_b = kMaxBatchSlots,
        bool stream0_fp32_anchor = true) noexcept {
        return kLegacyGdpRing7SlotMiB - bank_vram_mib(active_b, stream0_fp32_anchor);
    }

    bool stream0_fp32_anchor() const noexcept { return stream0_fp32_anchor_; }

    bool is_fp32_anchor_slot(uint8_t slot_idx) const noexcept {
        return stream0_fp32_anchor_ && slot_idx == 0u;
    }

    void reset_all() noexcept {
        anchor_fp32_.fill(0.0f);
        for (auto& s : shadow_fp16_) {
            s.fill(0u);
        }
        for (auto& r : fp32_ref_) {
            r.fill(0.0f);
        }
        for (uint32_t b = 0; b < kMaxBatchSlots; ++b) {
            metrics_[b] = GdpSlotDriftMetrics{};
            metrics_[b].is_fp32_anchor = is_fp32_anchor_slot(static_cast<uint8_t>(b));
        }
    }

    // Atomic slot reset on recycle: zeroes live FP32/FP16 state and reference shadow,
    // increments epoch, and clears owner metadata so zero residual state can leak.
    void reset_slot(uint8_t slot_idx) noexcept {
        if (slot_idx >= kMaxBatchSlots) {
            return;
        }
        if (is_fp32_anchor_slot(slot_idx)) {
            anchor_fp32_.fill(0.0f);
        } else {
            shadow_fp16_[slot_idx].fill(0u);
        }
        fp32_ref_[slot_idx].fill(0.0f);

        auto& m = metrics_[slot_idx];
        const uint64_t next_recycle = m.recycle_count + 1u;
        const uint64_t next_epoch = m.epoch + 1u;
        m = GdpSlotDriftMetrics{};
        m.recycle_count = next_recycle;
        m.epoch = next_epoch;
        m.is_fp32_anchor = is_fp32_anchor_slot(slot_idx);
    }

    // Assigns a request owner to a slot. If the slot previously belonged to a
    // different request (or is occupied), performs an atomic reset first.
    bool acquire_slot(uint8_t slot_idx, uint64_t request_id) noexcept {
        if (slot_idx >= kMaxBatchSlots || request_id == 0) {
            return false;
        }
        if (metrics_[slot_idx].owner_request_id != request_id || metrics_[slot_idx].occupied) {
            if (metrics_[slot_idx].owner_request_id != request_id) {
                reset_slot(slot_idx);
            }
        }
        metrics_[slot_idx].owner_request_id = request_id;
        metrics_[slot_idx].occupied = true;
        return true;
    }

    // Executes one linear recurrence update S_b[layer] <- alpha * S_b[layer] + k_b * v_b^T
    // strictly inside slot `slot_idx` and layer `layer`.
    void step_layer(
        uint8_t slot_idx,
        uint32_t layer,
        float alpha,
        const std::array<float, StateDimK>& k_vec,
        const std::array<float, StateDimV>& v_vec) noexcept
    {
        if (slot_idx >= kMaxBatchSlots || layer >= NumLayers) {
            return;
        }
        const size_t base = static_cast<size_t>(layer) * kLayerElems;
        const bool is_anchor = is_fp32_anchor_slot(slot_idx);

        double layer_max_abs = 0.0;
        double layer_sum_sq = 0.0;

        for (uint32_t i = 0; i < StateDimK; ++i) {
            const float ki = k_vec[i];
            const size_t row_off = base + static_cast<size_t>(i) * StateDimV;
            for (uint32_t j = 0; j < StateDimV; ++j) {
                const size_t idx = row_off + j;
                const float kv = ki * v_vec[j];

                if (is_anchor) {
                    const float updated = alpha * anchor_fp32_[idx] + kv;
                    anchor_fp32_[idx] = updated;
                    if (track_fp32_reference_) {
                        fp32_ref_[slot_idx][idx] = updated;
                    }
                } else {
                    const float prev = fp16_to_fp32(shadow_fp16_[slot_idx][idx]);
                    const float updated = alpha * prev + kv;
                    const uint16_t q16 = fp32_to_fp16_bits(updated);
                    shadow_fp16_[slot_idx][idx] = q16;

                    if (track_fp32_reference_) {
                        const float ref_updated = alpha * fp32_ref_[slot_idx][idx] + kv;
                        fp32_ref_[slot_idx][idx] = ref_updated;
                        const double deq = static_cast<double>(fp16_to_fp32(q16));
                        const double diff = std::fabs(deq - static_cast<double>(ref_updated));
                        if (diff > layer_max_abs) {
                            layer_max_abs = diff;
                        }
                        layer_sum_sq += diff * diff;
                    }
                }
            }
        }

        auto& m = metrics_[slot_idx];
        if (!is_anchor && track_fp32_reference_) {
            if (layer_max_abs > m.max_abs_drift) {
                m.max_abs_drift = layer_max_abs;
            }
            if (layer_max_abs > m.last_step_max_abs_drift) {
                m.last_step_max_abs_drift = layer_max_abs;
            }
            m.sum_sq_drift += layer_sum_sq;
            m.drift_samples += kLayerElems;
        }
    }

    // Marks the start of a new decode step for `slot_idx` (resets per-step max drift).
    void begin_slot_step(uint8_t slot_idx) noexcept {
        if (slot_idx >= kMaxBatchSlots) {
            return;
        }
        metrics_[slot_idx].last_step_max_abs_drift = 0.0;
    }

    void end_slot_step(uint8_t slot_idx) noexcept {
        if (slot_idx >= kMaxBatchSlots) {
            return;
        }
        ++metrics_[slot_idx].step_count;
    }

    // Reads dequantized float value at (slot, layer, i, j).
    float read_value(uint8_t slot_idx, uint32_t layer, uint32_t i, uint32_t j) const noexcept {
        if (slot_idx >= kMaxBatchSlots || layer >= NumLayers ||
            i >= StateDimK || j >= StateDimV) {
            return 0.0f;
        }
        const size_t idx = static_cast<size_t>(layer) * kLayerElems +
                           static_cast<size_t>(i) * StateDimV + j;
        if (is_fp32_anchor_slot(slot_idx)) {
            return anchor_fp32_[idx];
        }
        return fp16_to_fp32(shadow_fp16_[slot_idx][idx]);
    }

    // Reads raw FP16 bits for a shadow slot (returns 0 for anchor slot).
    uint16_t read_fp16_bits(uint8_t slot_idx, uint32_t layer, uint32_t i, uint32_t j) const noexcept {
        if (slot_idx >= kMaxBatchSlots || layer >= NumLayers ||
            i >= StateDimK || j >= StateDimV || is_fp32_anchor_slot(slot_idx)) {
            return 0u;
        }
        const size_t idx = static_cast<size_t>(layer) * kLayerElems +
                           static_cast<size_t>(i) * StateDimV + j;
        return shadow_fp16_[slot_idx][idx];
    }

    // Copies the full dequantized state of `slot_idx` into `out` (for verification).
    void snapshot_slot(uint8_t slot_idx, std::array<float, kSlotElems>& out) const noexcept {
        if (slot_idx >= kMaxBatchSlots) {
            out.fill(0.0f);
            return;
        }
        if (is_fp32_anchor_slot(slot_idx)) {
            out = anchor_fp32_;
            return;
        }
        for (size_t idx = 0; idx < kSlotElems; ++idx) {
            out[idx] = fp16_to_fp32(shadow_fp16_[slot_idx][idx]);
        }
    }

    // Copies the exact FP32 reference state of `slot_idx` into `out`.
    void snapshot_slot_reference(uint8_t slot_idx,
                                 std::array<float, kSlotElems>& out) const noexcept {
        if (slot_idx >= kMaxBatchSlots) {
            out.fill(0.0f);
            return;
        }
        out = fp32_ref_[slot_idx];
    }

    // Returns true if every element of `slot_idx` is identically zero.
    bool is_slot_zeroed(uint8_t slot_idx) const noexcept {
        if (slot_idx >= kMaxBatchSlots) {
            return false;
        }
        if (is_fp32_anchor_slot(slot_idx)) {
            for (float v : anchor_fp32_) {
                if (v != 0.0f) {
                    return false;
                }
            }
        } else {
            for (uint16_t h : shadow_fp16_[slot_idx]) {
                if (h != 0u) {
                    return false;
                }
            }
        }
        for (float v : fp32_ref_[slot_idx]) {
            if (v != 0.0f) {
                return false;
            }
        }
        return true;
    }

    // Computes a compact deterministic state summary for a slot (sum of S[l,0,0] across layers).
    double slot_trace_sum(uint8_t slot_idx) const noexcept {
        if (slot_idx >= kMaxBatchSlots) {
            return 0.0;
        }
        double acc = 0.0;
        for (uint32_t l = 0; l < NumLayers; ++l) {
            acc += static_cast<double>(read_value(slot_idx, l, 0u, 0u));
        }
        return acc;
    }

    uint64_t owner_request_id(uint8_t slot_idx) const noexcept {
        return (slot_idx < kMaxBatchSlots) ? metrics_[slot_idx].owner_request_id : 0u;
    }

    const GdpSlotDriftMetrics& metrics(uint8_t slot_idx) const noexcept {
        return metrics_[slot_idx];
    }

private:
    bool stream0_fp32_anchor_ = true;
    bool track_fp32_reference_ = true;
    std::array<float, kSlotElems> anchor_fp32_{};
    std::array<std::array<uint16_t, kSlotElems>, kMaxBatchSlots> shadow_fp16_{};
    std::array<std::array<float, kSlotElems>, kMaxBatchSlots> fp32_ref_{};
    std::array<GdpSlotDriftMetrics, kMaxBatchSlots> metrics_{};
};

// ============================================================================
// Simulated Per-Slot 8-Layer DSA KV Accumulator State
// ============================================================================

struct DsaSlotState {
    uint64_t owner_request_id = 0;
    uint64_t prefix_hash = 0;
    uint32_t kv_base_offset = 0;
    uint32_t kv_len = 0;
    std::array<float, kDsaLayers> layer_accum{};
    bool active = false;

    void reset() noexcept {
        owner_request_id = 0;
        prefix_hash = 0;
        kv_base_offset = 0;
        kv_len = 0;
        layer_accum.fill(0.0f);
        active = false;
    }
};

// ============================================================================
// Deterministic Synthetic Kernel Helpers (zero allocation, per-sequence pure)
// ============================================================================

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline float deterministic_unit_signed(uint64_t seed) noexcept {
    // Maps to [-1.0, +1.0] uniformly.
    const uint64_t r = splitmix64(seed) >> 40; // 24 bits
    return (static_cast<float>(r) / 8388607.5f) - 1.0f;
}

template <uint32_t StateDimK, uint32_t StateDimV>
inline void generate_gdp_step_kv(
    uint64_t request_id,
    uint32_t layer,
    uint32_t kv_pos,
    int32_t token_id,
    float& out_alpha,
    std::array<float, StateDimK>& out_k,
    std::array<float, StateDimV>& out_v) noexcept
{
    const uint64_t base_seed =
        splitmix64(request_id ^ (static_cast<uint64_t>(layer) << 32) ^
                   (static_cast<uint64_t>(kv_pos) << 12) ^
                   static_cast<uint64_t>(static_cast<uint32_t>(token_id)));

    // Contractive decay alpha in [0.78, 0.88] keeps steady-state |S| <= ~0.6 so
    // FP16 rounding stays bounded well below 5e-3 over long sequences.
    const float u_a = static_cast<float>((splitmix64(base_seed + 1u) >> 40)) / 16777215.0f;
    out_alpha = 0.78f + 0.10f * u_a;

    // Small bounded k, v vectors (|k_i * v_j| <= 0.0625).
    for (uint32_t i = 0; i < StateDimK; ++i) {
        out_k[i] = 0.25f * deterministic_unit_signed(base_seed + 101u + i);
    }
    for (uint32_t j = 0; j < StateDimV; ++j) {
        out_v[j] = 0.25f * deterministic_unit_signed(base_seed + 307u + j);
    }
}

inline float compute_dsa_layer_delta(
    uint64_t request_id,
    uint32_t dsa_layer,
    uint32_t kv_pos,
    int32_t token_id) noexcept
{
    const uint64_t seed =
        splitmix64(0xD5A00000ULL ^ request_id ^
                   (static_cast<uint64_t>(dsa_layer) << 28) ^
                   (static_cast<uint64_t>(kv_pos) << 8) ^
                   static_cast<uint64_t>(static_cast<uint32_t>(token_id)));
    return 0.05f * deterministic_unit_signed(seed);
}

inline int32_t deterministic_next_token(
    uint64_t request_id,
    uint32_t kv_pos,
    int32_t prev_token) noexcept
{
    const uint64_t h = splitmix64(
        request_id ^ (static_cast<uint64_t>(kv_pos) * 0x9E3779B1ULL) ^
        static_cast<uint64_t>(static_cast<uint32_t>(prev_token)));
    // Stay strictly in positive non-special token IDs [1024, 65535].
    return static_cast<int32_t>(1024u + (h % 64512u));
}

// ============================================================================
// BatchDecodeDriver: Scheduler -> DispatchTable -> GDP+DSA Step -> Commit/Recycle
// ============================================================================

struct DriverStepResult {
    batch_sched::BatchDecodeStepPlan plan{};
    BatchTokenDispatchTable dispatch{};
    std::array<int32_t, kMaxBatchSlots> sampled_tokens{};
    std::array<uint32_t, kMaxBatchSlots> accepted_counts{};
    std::array<bool, kMaxBatchSlots> eos_flags{};
    std::array<float, kMaxBatchSlots> step_logit_summary{};
    uint32_t finished_count = 0;
    uint32_t recycled_slots = 0;
    uint32_t step_alloc_free_marker = 1; // Constant marker confirming hot-loop path executed
    bool executed = false;
};

struct DriverStats {
    uint64_t total_steps = 0;
    uint64_t total_slot_steps = 0;
    uint64_t total_gdp_layer_updates = 0;
    uint64_t total_dsa_layer_updates = 0;
    uint64_t total_slot_resets = 0;
    uint64_t total_tokens_sampled = 0;
    uint64_t total_requests_completed = 0;
    uint64_t total_requests_aborted = 0;
    uint32_t max_active_b = 0;
    double max_shadow_fp16_drift = 0.0;
    double max_anchor_fp32_drift = 0.0;
};

template <uint32_t NumGdpLayers = kGdpLayers,
          uint32_t StateDimK = 8,
          uint32_t StateDimV = 8>
class BatchDecodeDriver {
public:
    using StateBank = BatchGdpStateBank<NumGdpLayers, StateDimK, StateDimV>;

    // Optional hook invoked right before a slot's GDP/DSA state is atomically reset
    // due to EOS, max_new_tokens, or abort. Zero-allocation plain function pointer.
    using OnSlotFinalizeFn = void (*)(
        void* user_ctx,
        uint64_t request_id,
        uint8_t gdp_slot_idx,
        bool is_fp32_anchor,
        batch_sched::FinishReason reason,
        const StateBank& bank,
        const DsaSlotState& dsa_state) noexcept;

    explicit BatchDecodeDriver(const batch_sched::SchedulerConfig& cfg = {},
                               bool track_fp32_reference = true) noexcept
        : scheduler_(cfg),
          gdp_bank_(cfg.stream0_fp32_anchor, track_fp32_reference)
    {
        reset();
    }

    void reset() noexcept {
        scheduler_.reset();
        gdp_bank_.reset_all();
        for (auto& d : dsa_slots_) {
            d.reset();
        }
        for (auto& r : live_reqs_) {
            r = LiveRequestMeta{};
        }
        stats_ = DriverStats{};
        next_prefix_base_ = 0;
        for (auto& p : prefix_groups_) {
            p = PrefixGroupEntry{};
        }
    }

    void set_finalize_callback(OnSlotFinalizeFn fn, void* user_ctx) noexcept {
        on_finalize_fn_ = fn;
        on_finalize_ctx_ = user_ctx;
    }

    batch_sched::AdmitStatus submit_request(
        const batch_sched::BatchRequestSpec& spec,
        int32_t initial_token = 1024,
        uint32_t eos_after_tokens = 0) noexcept
    {
        const auto status = scheduler_.submit_request(spec);
        if (status == batch_sched::AdmitStatus::AdmittedImmediate ||
            status == batch_sched::AdmitStatus::Queued) {
            record_live_request(spec.request_id, spec.prefix_hash, initial_token,
                                spec.max_new_tokens, eos_after_tokens);
            // Register shared prefix base offset if non-zero.
            if (spec.prefix_hash != 0u) {
                (void)get_or_assign_prefix_base(spec.prefix_hash);
            }
        }
        return status;
    }

    bool abort_request(uint64_t request_id) noexcept {
        if (request_id == 0) {
            return false;
        }
        // Locate owning active slot (if any) before scheduler clears it.
        int8_t active_slot = -1;
        for (uint32_t i = 0; i < kMaxBatchSlots; ++i) {
            const auto& s = scheduler_.slot(static_cast<uint8_t>(i));
            if (s.active && s.request_id == request_id) {
                active_slot = static_cast<int8_t>(s.gdp_slot_idx);
                break;
            }
        }

        if (!scheduler_.abort_request(request_id)) {
            return false;
        }

        if (active_slot >= 0) {
            const uint8_t sidx = static_cast<uint8_t>(active_slot);
            if (on_finalize_fn_ != nullptr) {
                on_finalize_fn_(on_finalize_ctx_, request_id, sidx,
                                gdp_bank_.is_fp32_anchor_slot(sidx),
                                batch_sched::FinishReason::Aborted,
                                gdp_bank_, dsa_slots_[sidx]);
            }
            recycle_slot_state(sidx);
        }
        remove_live_request(request_id);
        ++stats_.total_requests_aborted;
        return true;
    }

    // Executes one full continuous-batch decode step with ZERO heap allocations:
    //   1. scheduler_.plan_decode_step()
    //   2. Ensure freshly admitted/reassigned slots are atomically reset
    //   3. Build compact POD BatchTokenDispatchTable
    //   4. Execute per-slot 32-layer GDP-H3 recurrence + 8-layer DSA update
    //   5. Sample next token & evaluate EOS/max_new_tokens
    //   6. Commit to scheduler & atomically recycle finished slots
    DriverStepResult step() noexcept {
        DriverStepResult res{};
        res.plan = scheduler_.plan_decode_step();
        if (!res.plan.valid || res.plan.active_count == 0) {
            return res;
        }

        const uint32_t b = std::min<uint32_t>(res.plan.active_count, kMaxBatchSlots);
        std::array<int32_t, kMaxBatchSlots> cur_tokens{};
        std::array<uint32_t, kMaxBatchSlots> dsa_bases{};

        // Prepare dispatch arrays and ensure clean slot ownership (zero state leak).
        for (uint32_t i = 0; i < b; ++i) {
            const uint64_t req_id = res.plan.request_ids[i];
            const uint8_t gdp_slot = res.plan.gdp_slot_indices[i];
            const uint64_t prefix_hash = res.plan.prefix_hashes[i];

            if (gdp_bank_.owner_request_id(gdp_slot) != req_id) {
                gdp_bank_.acquire_slot(gdp_slot, req_id);
                dsa_slots_[gdp_slot].reset();
                dsa_slots_[gdp_slot].owner_request_id = req_id;
                dsa_slots_[gdp_slot].prefix_hash = prefix_hash;
                dsa_slots_[gdp_slot].kv_base_offset =
                    (prefix_hash != 0u)
                        ? get_or_assign_prefix_base(prefix_hash)
                        : (static_cast<uint32_t>(gdp_slot) * kDefaultSlotKvStrideTokens);
                dsa_slots_[gdp_slot].active = true;
                ++stats_.total_slot_resets;
            }

            LiveRequestMeta* meta = find_live_request(req_id);
            cur_tokens[i] = (meta != nullptr) ? meta->next_token : 1024;
            dsa_bases[i] = dsa_slots_[gdp_slot].kv_base_offset;
        }

        res.dispatch = build_dispatch_table(
            res.plan, cur_tokens, dsa_bases, scheduler_.config().stream0_fp32_anchor);
        if (!validate_dispatch_table(res.dispatch)) {
            return res;
        }

        // Execute multi-sequence GDP-H3 (32 layers) + DSA (8 layers) step.
        std::array<float, StateDimK> k_vec{};
        std::array<float, StateDimV> v_vec{};

        for (uint32_t i = 0; i < res.dispatch.active_b; ++i) {
            const uint64_t req_id = res.plan.request_ids[i];
            const uint8_t gdp_slot = res.dispatch.gdp_slot_idx[i];
            const uint32_t kv_pos = res.dispatch.kv_positions[i];
            const int32_t tok = res.dispatch.token_ids[i];

            gdp_bank_.begin_slot_step(gdp_slot);
            for (uint32_t l = 0; l < NumGdpLayers; ++l) {
                float alpha = 0.0f;
                generate_gdp_step_kv<StateDimK, StateDimV>(
                    req_id, l, kv_pos, tok, alpha, k_vec, v_vec);
                gdp_bank_.step_layer(gdp_slot, l, alpha, k_vec, v_vec);
                ++stats_.total_gdp_layer_updates;
            }
            gdp_bank_.end_slot_step(gdp_slot);

            auto& dsa = dsa_slots_[gdp_slot];
            float dsa_sum = 0.0f;
            for (uint32_t dl = 0; dl < kDsaLayers; ++dl) {
                const float delta = compute_dsa_layer_delta(req_id, dl, kv_pos, tok);
                dsa.layer_accum[dl] += delta;
                dsa_sum += dsa.layer_accum[dl];
                ++stats_.total_dsa_layer_updates;
            }
            dsa.kv_len = kv_pos + 1u;

            // Update global drift high-water marks.
            const auto& m = gdp_bank_.metrics(gdp_slot);
            if (m.is_fp32_anchor) {
                if (m.max_abs_drift > stats_.max_anchor_fp32_drift) {
                    stats_.max_anchor_fp32_drift = m.max_abs_drift;
                }
            } else {
                if (m.max_abs_drift > stats_.max_shadow_fp16_drift) {
                    stats_.max_shadow_fp16_drift = m.max_abs_drift;
                }
            }

            // Sample next token & check EOS/max_new_tokens.
            const int32_t sampled = deterministic_next_token(req_id, kv_pos, tok);
            res.sampled_tokens[i] = sampled;
            res.accepted_counts[i] = 1u;
            res.step_logit_summary[i] =
                static_cast<float>(gdp_bank_.slot_trace_sum(gdp_slot)) + dsa_sum;

            LiveRequestMeta* meta = find_live_request(req_id);
            bool eos = false;
            if (meta != nullptr) {
                meta->next_token = sampled;
                ++meta->tokens_generated;
                if (meta->eos_after_tokens > 0 &&
                    meta->tokens_generated >= meta->eos_after_tokens) {
                    eos = true;
                }
            }
            res.eos_flags[i] = eos;
            ++stats_.total_slot_steps;
            ++stats_.total_tokens_sampled;
        }

        // Snapshot slot ownership before commit_step recycles finished slots.
        std::array<bool, kMaxBatchSlots> will_finish{};
        std::array<batch_sched::FinishReason, kMaxBatchSlots> finish_reasons{};
        for (uint32_t i = 0; i < b; ++i) {
            const uint8_t sid = res.plan.slot_ids[i];
            const auto& s = scheduler_.slot(sid);
            if (res.eos_flags[i]) {
                will_finish[i] = true;
                finish_reasons[i] = batch_sched::FinishReason::Eos;
            } else if (s.active && (s.tokens_generated + res.accepted_counts[i] >= s.max_new_tokens)) {
                will_finish[i] = true;
                finish_reasons[i] = batch_sched::FinishReason::MaxTokens;
            }
        }

        // Finalize callback fires before recycling so callers can inspect final exact state.
        for (uint32_t i = 0; i < b; ++i) {
            if (!will_finish[i]) {
                continue;
            }
            const uint8_t gdp_slot = res.plan.gdp_slot_indices[i];
            if (on_finalize_fn_ != nullptr) {
                on_finalize_fn_(on_finalize_ctx_, res.plan.request_ids[i], gdp_slot,
                                gdp_bank_.is_fp32_anchor_slot(gdp_slot),
                                finish_reasons[i], gdp_bank_, dsa_slots_[gdp_slot]);
            }
        }

        res.finished_count = scheduler_.commit_step(
            res.plan, res.accepted_counts, res.eos_flags);

        // Atomically recycle every finished slot.
        for (uint32_t i = 0; i < b; ++i) {
            if (!will_finish[i]) {
                continue;
            }
            const uint8_t gdp_slot = res.plan.gdp_slot_indices[i];
            recycle_slot_state(gdp_slot);
            remove_live_request(res.plan.request_ids[i]);
            ++res.recycled_slots;
            ++stats_.total_requests_completed;
        }

        ++stats_.total_steps;
        if (res.dispatch.active_b > stats_.max_active_b) {
            stats_.max_active_b = res.dispatch.active_b;
        }
        res.executed = true;
        return res;
    }

    const batch_sched::ContinuousBatchScheduler& scheduler() const noexcept { return scheduler_; }
    const StateBank& gdp_bank() const noexcept { return gdp_bank_; }
    const DsaSlotState& dsa_slot(uint8_t slot_idx) const noexcept { return dsa_slots_[slot_idx]; }
    const DriverStats& stats() const noexcept { return stats_; }

    uint32_t active_count() const noexcept { return scheduler_.active_count(); }
    uint32_t queued_count() const noexcept { return scheduler_.queued_count(); }
    bool is_idle() const noexcept { return active_count() == 0 && queued_count() == 0; }

    double aggregate_speedup_vs_serial_b1() const noexcept {
        return scheduler_.aggregate_speedup_vs_serial_b1();
    }

    static constexpr double vram_mib_b8_m1(bool stream0_fp32_anchor = true) noexcept {
        return StateBank::bank_vram_mib(kMaxBatchSlots, stream0_fp32_anchor);
    }

private:
    struct LiveRequestMeta {
        uint64_t request_id = 0;
        uint64_t prefix_hash = 0;
        int32_t next_token = 0;
        uint32_t max_new_tokens = 0;
        uint32_t tokens_generated = 0;
        uint32_t eos_after_tokens = 0;
        bool valid = false;
    };

    struct PrefixGroupEntry {
        uint64_t prefix_hash = 0;
        uint32_t base_offset = 0;
        bool valid = false;
    };

    void record_live_request(uint64_t request_id,
                             uint64_t prefix_hash,
                             int32_t initial_token,
                             uint32_t max_new_tokens,
                             uint32_t eos_after_tokens) noexcept {
        for (auto& r : live_reqs_) {
            if (!r.valid) {
                r.request_id = request_id;
                r.prefix_hash = prefix_hash;
                r.next_token = initial_token;
                r.max_new_tokens = max_new_tokens;
                r.tokens_generated = 0;
                r.eos_after_tokens = eos_after_tokens;
                r.valid = true;
                return;
            }
        }
    }

    LiveRequestMeta* find_live_request(uint64_t request_id) noexcept {
        for (auto& r : live_reqs_) {
            if (r.valid && r.request_id == request_id) {
                return &r;
            }
        }
        return nullptr;
    }

    void remove_live_request(uint64_t request_id) noexcept {
        for (auto& r : live_reqs_) {
            if (r.valid && r.request_id == request_id) {
                r = LiveRequestMeta{};
                return;
            }
        }
    }

    uint32_t get_or_assign_prefix_base(uint64_t prefix_hash) noexcept {
        for (const auto& p : prefix_groups_) {
            if (p.valid && p.prefix_hash == prefix_hash) {
                return p.base_offset;
            }
        }
        for (auto& p : prefix_groups_) {
            if (!p.valid) {
                p.prefix_hash = prefix_hash;
                p.base_offset = next_prefix_base_;
                p.valid = true;
                next_prefix_base_ += kDefaultPrefixStrideTokens;
                return p.base_offset;
            }
        }
        return 0u;
    }

    void recycle_slot_state(uint8_t slot_idx) noexcept {
        gdp_bank_.reset_slot(slot_idx);
        dsa_slots_[slot_idx].reset();
        ++stats_.total_slot_resets;
    }

    batch_sched::ContinuousBatchScheduler scheduler_{};
    StateBank gdp_bank_;
    std::array<DsaSlotState, kMaxBatchSlots> dsa_slots_{};
    std::array<LiveRequestMeta, kMaxLiveRequests> live_reqs_{};
    std::array<PrefixGroupEntry, kMaxLiveRequests> prefix_groups_{};
    uint32_t next_prefix_base_ = 0;
    DriverStats stats_{};
    OnSlotFinalizeFn on_finalize_fn_ = nullptr;
    void* on_finalize_ctx_ = nullptr;
};

}  // namespace hf::nemochonk::batch_adapter
