#pragma once

// Wave-153-B:
//   Pillar 1 (N113-H252B / N113-H260B): DualSinkFp16AnchorBank
//     - 4 static BOS sinks + K_s in {4, 8, 12} dynamic secondary attention-sink
//       anchors stored in exact IEEE-754 FP16 (uint16_t) across kDsaLayers = 8
//       NoPE-DSA layers (d_k = 256).
//     - Clamped power-of-2 Ruiz diagonal equalization (|log2(d)| <= 7) that
//       preserves exact dot-product equivalence q^T k = (q * d)^T (k / d) while
//       dramatically shrinking K4V2 per-token dynamic range.
//     - O(log K_s) binary min-heap tracker evicting lowest-score secondary sink
//       outside BOS [0..3] and recent window [seq_len - 128, seq_len).
//     - Strict byte budgets: K_s=4 -> 80 KiB, K_s=8 -> 112 KiB, K_s=12 -> 144 KiB.
//
//   Pillar 2 (N113-H258A): OcuLinkAlpRdCodec + MstepAppendCoalescer
//     - Exact 0-ULP lossless ALP_RD (left/right bit-split + <=16-entry prefix
//       dictionary + exception list) codec for FP16/BF16 uint16_t scales with
//       automatic RAW fallback (zero bloat guarantee on random/NaN/Inf streams).
//     - Commit-only M-step append coalescer preserving the 64-byte
//       AppendChunkHdr wire ABI (pro7_ipc_protocol.hpp) and chunking up to
//       kMaxAppendChunkTokens = 4096 rows per RPC.
//
// Pure ISO C++20: zero <regex>, zero __int128, zero CUDA/HIP dependencies.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace hf::nemochonk::w153b {

// ---------------------------------------------------------------------------
// Core v7.5-S / Pro-VII Protocol Geometry Constants (pro7_ipc_protocol.hpp)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kDsaLayers            = 8u;
inline constexpr uint32_t kHeadDim              = 256u;
inline constexpr uint32_t kQHeads               = 16u;
inline constexpr uint32_t kBosSinks             = 4u;
inline constexpr uint32_t kRecentWindow         = 128u;
inline constexpr uint32_t kMaxDynamicSinks      = 12u;
inline constexpr int32_t  kRuizMaxLog2          = 7;

inline constexpr uint64_t kK4V2RowBytes         = 240ull;
inline constexpr uint64_t kIdxI4RowBytes        = 72ull;
inline constexpr uint64_t kFp16KvRowBytes       = uint64_t{kHeadDim} * 2ull * sizeof(uint16_t); // 1024 B (K+V FP16)
inline constexpr uint32_t kMaxAppendChunkTokens = 4096u;
inline constexpr uint32_t kInvalidTokenPos      = 0xFFFFFFFFu;
inline constexpr uint16_t kInvalidKvSlot        = 0xFFFFu;

constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ull) / a * a;
}

// ABI-compatible 64-byte header matching hf::pro7_sidecar::AppendChunkHdr.
struct alignas(64) AppendChunkHdr {
    uint32_t n_tok = 0u;
    uint32_t n_skv = 0u;
    uint32_t pad[14]{};
};
static_assert(sizeof(AppendChunkHdr) == 64u && alignof(AppendChunkHdr) == 64u,
              "AppendChunkHdr must match 64-byte pro7_ipc_protocol ABI");

constexpr uint64_t append_payload_bytes(uint32_t n_tok,
                                        uint32_t n_skv = 0u,
                                        bool dual_k8v8 = false) noexcept {
    const uint64_t hdr       = sizeof(AppendChunkHdr);
    const uint64_t k4v2      = align_up_u64(uint64_t{n_tok} * kK4V2RowBytes, 64ull);
    const uint64_t idx       = align_up_u64(uint64_t{n_tok} * kIdxI4RowBytes, 64ull);
    const uint64_t pin       = align_up_u64((uint64_t{n_tok} + 7ull) / 8ull, 64ull);
    const uint64_t rec_bytes = 8ull + (dual_k8v8 ? 576ull : 336ull);
    const uint64_t skv       = align_up_u64(uint64_t{n_skv} * rec_bytes, 64ull);
    return hdr + k4v2 + idx + pin + skv;
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 binary32 <-> binary16 Converter (Round-to-Nearest-Even)
// ---------------------------------------------------------------------------
constexpr uint16_t f32_to_f16_bits(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        // Inf or NaN: preserve Inf; map NaN to quiet NaN preserving upper payload.
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        const uint16_t payload = static_cast<uint16_t>((mant >> 13) & 0x03FFu);
        return static_cast<uint16_t>(sign | 0x7E00u | (payload ? payload : 1u));
    }

    if (exp <= 0) {
        if (exp < -10) {
            // Underflows to signed zero.
            return static_cast<uint16_t>(sign);
        }
        // Subnormal binary16 with round-to-nearest-even.
        const uint32_t full_mant = mant | 0x00800000u;
        const uint32_t shift     = static_cast<uint32_t>(14 - exp); // [14..24]
        const uint32_t half_lsb  = 1u << (shift - 1u);
        const uint32_t rem_mask  = (1u << shift) - 1u;
        uint32_t sub = full_mant >> shift;
        const uint32_t rem = full_mant & rem_mask;
        if (rem > half_lsb || (rem == half_lsb && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }

    if (exp >= 31) {
        // Overflow to signed Inf.
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Normal binary16 with round-to-nearest-even.
    uint32_t h_exp  = static_cast<uint32_t>(exp);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

constexpr float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t{h} & 0x8000u) << 16;
    const uint32_t exp  = (uint32_t{h} >> 10) & 0x1Fu;
    const uint32_t mant = uint32_t{h} & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        // Normalize subnormal.
        uint32_t m = mant;
        uint32_t e = 127u - 15u + 1u;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (e << 23) | (m << 13));
    }

    if (exp == 31u) {
        // Inf or NaN.
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }

    const uint32_t e = exp + (127u - 15u);
    return std::bit_cast<float>(sign | (e << 23) | (mant << 13));
}

// ===========================================================================
// Pillar 1: DualSinkFp16AnchorBank (N113-H252B / N113-H260B)
// ===========================================================================

struct SinkSlotMeta {
    uint32_t token_pos      = kInvalidTokenPos;
    float    score          = 0.0f;
    uint32_t last_seen_step = 0u;
    uint16_t hits           = 0u;
    uint16_t kv_slot        = kInvalidKvSlot;
};
static_assert(sizeof(SinkSlotMeta) == 16u, "SinkSlotMeta must be 16 B");

struct alignas(64) SinkLayerTracker {
    SinkSlotMeta slots[kMaxDynamicSinks]{};      // 192 B (binary min-heap ordered by score)
    uint32_t bos_pos[kBosSinks]{0u, 1u, 2u, 3u}; //  16 B
    uint32_t active_count       = 0u;            //   4 B
    uint32_t k_cap              = 8u;            //   4 B
    uint32_t seq_len            = 0u;            //   4 B
    uint32_t recent_window      = kRecentWindow; //   4 B
    uint32_t step               = 0u;            //   4 B
    uint32_t bos_valid_mask     = 0u;            //   4 B
    uint64_t promotions         = 0u;            //   8 B
    uint64_t evictions          = 0u;            //   8 B
    uint64_t updates            = 0u;            //   8 B
    uint64_t skipped_bos_recent = 0u;            //   8 B
    int8_t   ruiz_log2_k[kHeadDim]{};            // 256 B (clamped |e_c| <= kRuizMaxLog2)
    uint8_t  reserved[504]{};                    // pad to exact 1024 B/layer (8 KiB total)
};
static_assert(sizeof(SinkLayerTracker) == 1024u,
              "SinkLayerTracker must be exactly 1024 B (8 KiB across 8 layers)");

// Exact byte-budget helper matching H260B (8 KiB/tok FP16 + 8 KiB Ruiz + 8 KiB tracker).
constexpr size_t dual_sink_budget_bytes(size_t k_dynamic) noexcept {
    const size_t fp16_per_tok = size_t{kDsaLayers} * size_t{kHeadDim} * 2u * sizeof(uint16_t); // 8 KiB
    const size_t ruiz_bytes   = size_t{kDsaLayers} * size_t{kHeadDim} * sizeof(float);        // 8 KiB
    const size_t track_bytes  = size_t{kDsaLayers} * sizeof(SinkLayerTracker);                // 8 KiB
    return fp16_per_tok * (size_t{kBosSinks} + k_dynamic) + ruiz_bytes + track_bytes;
}

static_assert(dual_sink_budget_bytes(4u)  ==  80u * 1024u, "K_s=4 must be 80 KiB");
static_assert(dual_sink_budget_bytes(8u)  == 112u * 1024u, "K_s=8 must be 112 KiB");
static_assert(dual_sink_budget_bytes(12u) == 144u * 1024u, "K_s=12 must be 144 KiB");

struct RuizStats {
    float   dynamic_range_before = 1.0f;
    float   dynamic_range_after  = 1.0f;
    int32_t max_abs_log2         = 0;
    int32_t iters_run            = 0;
};

// Compute clamped power-of-2 Ruiz diagonal equalization factors d[c] = 2^{e_c}
// (|e_c| <= max_log2) such that transformed keys k_eq[c] = k[c] / d[c] and
// transformed queries q_eq[c] = q[c] * d[c] satisfy q_eq^T k_eq == q^T k exactly.
inline RuizStats ruiz_equalize_sink_keys(std::span<const float> keys_row_major,
                                         size_t n_rows,
                                         size_t dim,
                                         std::span<float> out_d_pow2,
                                         std::span<int8_t> out_log2_e,
                                         int max_iters = 24,
                                         int32_t max_log2 = kRuizMaxLog2) noexcept {
    RuizStats stats{};
    if (dim == 0u || out_d_pow2.size() < dim || out_log2_e.size() < dim) {
        return stats;
    }
    const int32_t clamp_lim = std::clamp(max_log2, 0, 15);
    if (n_rows == 0u || keys_row_major.size() < n_rows * dim) {
        for (size_t c = 0u; c < dim; ++c) {
            out_d_pow2[c] = 1.0f;
            out_log2_e[c] = 0;
        }
        return stats;
    }

    std::vector<double> d_col(dim, 1.0);
    std::vector<double> d_row(n_rows, 1.0);

    auto calc_row_range = [&](const std::vector<double>& col_div) noexcept -> float {
        double worst = 1.0;
        for (size_t r = 0u; r < n_rows; ++r) {
            double rmax = 0.0;
            double rms_sq = 0.0;
            for (size_t c = 0u; c < dim; ++c) {
                const double v = std::abs(static_cast<double>(keys_row_major[r * dim + c]) / col_div[c]);
                if (std::isfinite(v)) {
                    rmax = std::max(rmax, v);
                    rms_sq += v * v;
                }
            }
            const double rms = std::sqrt(rms_sq / static_cast<double>(dim));
            if (rms > 1e-12) {
                worst = std::max(worst, rmax / rms);
            }
        }
        return static_cast<float>(worst);
    };

    stats.dynamic_range_before = calc_row_range(d_col);

    // Alternating Ruiz equilibration: L2-RMS row normalization protects against
    // sink-row spikes without biasing outlier columns, paired with L-inf column
    // equalization to minimize worst-case per-token K4 dynamic range.
    for (int it = 0; it < std::max(1, max_iters); ++it) {
        ++stats.iters_run;
        for (size_t r = 0u; r < n_rows; ++r) {
            double sum_sq = 0.0;
            for (size_t c = 0u; c < dim; ++c) {
                const double v = static_cast<double>(keys_row_major[r * dim + c]) /
                                 (d_row[r] * d_col[c]);
                if (std::isfinite(v)) {
                    sum_sq += v * v;
                }
            }
            const double rms = std::sqrt(sum_sq / static_cast<double>(dim));
            if (rms > 1e-12) {
                d_row[r] *= rms;
            }
        }
        double max_col_change = 1.0;
        for (size_t c = 0u; c < dim; ++c) {
            double cmax = 0.0;
            for (size_t r = 0u; r < n_rows; ++r) {
                const double v = std::abs(static_cast<double>(keys_row_major[r * dim + c])) /
                                 (d_row[r] * d_col[c]);
                if (std::isfinite(v) && v > cmax) {
                    cmax = v;
                }
            }
            if (cmax > 1e-12) {
                d_col[c] *= cmax;
                max_col_change = std::max(max_col_change, std::max(cmax, 1.0 / cmax));
            }
        }
        if (max_col_change < 1.005) {
            break;
        }
    }

    // Center column factors by median log2 so non-outlier channels stay near 2^0 = 1.
    std::vector<double> logs(dim, 0.0);
    for (size_t c = 0u; c < dim; ++c) {
        const double val = (d_col[c] > 1e-12 && std::isfinite(d_col[c])) ? d_col[c] : 1.0;
        logs[c] = std::log2(val);
    }
    std::vector<double> sorted_logs = logs;
    std::nth_element(sorted_logs.begin(),
                     sorted_logs.begin() + static_cast<std::ptrdiff_t>(dim / 2u),
                     sorted_logs.end());
    const double center = sorted_logs[dim / 2u];

    std::vector<double> d_pow2_d(dim, 1.0);
    int32_t max_abs_e = 0;
    for (size_t c = 0u; c < dim; ++c) {
        const int32_t raw_e = static_cast<int32_t>(std::llround(logs[c] - center));
        const int32_t e     = std::clamp(raw_e, -clamp_lim, clamp_lim);
        out_log2_e[c]       = static_cast<int8_t>(e);
        const float dp      = std::ldexp(1.0f, e);
        out_d_pow2[c]       = dp;
        d_pow2_d[c]         = static_cast<double>(dp);
        max_abs_e           = std::max(max_abs_e, e < 0 ? -e : e);
    }

    stats.max_abs_log2        = max_abs_e;
    stats.dynamic_range_after = calc_row_range(d_pow2_d);
    return stats;
}

template <size_t KDynamic = kMaxDynamicSinks>
class DualSinkFp16AnchorBank {
    static_assert(KDynamic > 0u && KDynamic <= kMaxDynamicSinks,
                  "KDynamic must be in [1, 12]");

public:
    static constexpr size_t kDynamicCap = KDynamic;
    static constexpr size_t kByteBudget = dual_sink_budget_bytes(KDynamic);

    DualSinkFp16AnchorBank() noexcept {
        reset();
    }

    void reset(uint32_t active_k_cap = static_cast<uint32_t>(KDynamic),
               uint32_t recent_window = kRecentWindow) noexcept {
        std::memset(bos_k_, 0, sizeof(bos_k_));
        std::memset(bos_v_, 0, sizeof(bos_v_));
        std::memset(dyn_k_, 0, sizeof(dyn_k_));
        std::memset(dyn_v_, 0, sizeof(dyn_v_));
        const uint32_t clamped_cap = std::min<uint32_t>(active_k_cap, static_cast<uint32_t>(KDynamic));
        for (uint32_t l = 0u; l < kDsaLayers; ++l) {
            for (uint32_t c = 0u; c < kHeadDim; ++c) {
                ruiz_k_scale_[l][c] = 1.0f;
            }
            tracker_[l] = SinkLayerTracker{};
            tracker_[l].k_cap = clamped_cap;
            tracker_[l].recent_window = recent_window;
            for (uint32_t s = 0u; s < kBosSinks; ++s) {
                tracker_[l].bos_pos[s] = s;
            }
        }
    }

    bool set_ruiz_factors(uint32_t layer,
                          std::span<const float> d_pow2,
                          std::span<const int8_t> log2_e) noexcept {
        if (layer >= kDsaLayers || d_pow2.size() < kHeadDim || log2_e.size() < kHeadDim) {
            return false;
        }
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            if (!std::isfinite(d_pow2[c]) || d_pow2[c] <= 0.0f) {
                return false;
            }
            const int32_t e = std::clamp(static_cast<int32_t>(log2_e[c]), -kRuizMaxLog2, kRuizMaxLog2);
            tracker_[layer].ruiz_log2_k[c] = static_cast<int8_t>(e);
            ruiz_k_scale_[layer][c] = std::ldexp(1.0f, e);
        }
        return true;
    }

    RuizStats fit_ruiz_from_keys(uint32_t layer,
                                 std::span<const float> keys_row_major,
                                 size_t n_rows,
                                 int max_iters = 24) noexcept {
        if (layer >= kDsaLayers) {
            return RuizStats{};
        }
        std::array<float, kHeadDim> d{};
        std::array<int8_t, kHeadDim> e{};
        const RuizStats st = ruiz_equalize_sink_keys(
            keys_row_major, n_rows, kHeadDim, d, e, max_iters, kRuizMaxLog2);
        (void)set_ruiz_factors(layer, d, e);
        return st;
    }

    void equalize_key_inplace(uint32_t layer, std::span<float> k) const noexcept {
        if (layer >= kDsaLayers || k.size() < kHeadDim) return;
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            k[c] /= ruiz_k_scale_[layer][c];
        }
    }

    void equalize_query_inplace(uint32_t layer, std::span<float> q) const noexcept {
        if (layer >= kDsaLayers || q.size() < kHeadDim) return;
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            q[c] *= ruiz_k_scale_[layer][c];
        }
    }

    bool set_bos_anchor(uint32_t layer,
                        uint32_t slot,
                        uint32_t token_pos,
                        std::span<const float> k_f32,
                        std::span<const float> v_f32) noexcept {
        if (layer >= kDsaLayers || slot >= kBosSinks ||
            k_f32.size() < kHeadDim || v_f32.size() < kHeadDim) {
            return false;
        }
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            bos_k_[layer][slot][c] = f32_to_f16_bits(k_f32[c]);
            bos_v_[layer][slot][c] = f32_to_f16_bits(v_f32[c]);
        }
        tracker_[layer].bos_pos[slot] = token_pos;
        tracker_[layer].bos_valid_mask |= (1u << slot);
        return true;
    }

    bool is_protected_bos_or_recent(uint32_t layer, uint32_t token_pos, uint32_t seq_len) const noexcept {
        if (layer >= kDsaLayers) return false;
        const auto& tr = tracker_[layer];
        if (token_pos < kBosSinks) return true;
        for (uint32_t s = 0u; s < kBosSinks; ++s) {
            if ((tr.bos_valid_mask & (1u << s)) != 0u && tr.bos_pos[s] == token_pos) {
                return true;
            }
        }
        if (seq_len > tr.recent_window && token_pos >= (seq_len - tr.recent_window)) {
            return true;
        }
        return false;
    }

    // Observe an online attention-mass reading for token_pos.
    // Returns true if token_pos was newly promoted into or refreshed in the dynamic anchor bank.
    bool observe_token(uint32_t layer,
                       uint32_t token_pos,
                       float attn_mass,
                       uint32_t seq_len,
                       std::span<const float> k_f32,
                       std::span<const float> v_f32) noexcept {
        if (layer >= kDsaLayers || k_f32.size() < kHeadDim || v_f32.size() < kHeadDim) {
            return false;
        }
        if (!std::isfinite(attn_mass) || attn_mass <= 0.0f) {
            return false;
        }
        auto& tr = tracker_[layer];
        tr.seq_len = std::max(tr.seq_len, seq_len);
        ++tr.step;

        if (tr.k_cap == 0u || is_protected_bos_or_recent(layer, token_pos, seq_len)) {
            ++tr.skipped_bos_recent;
            return false;
        }

        // Refresh if already tracked (O(K_s), K_s <= 12).
        for (uint32_t i = 0u; i < tr.active_count; ++i) {
            if (tr.slots[i].token_pos == token_pos) {
                tr.slots[i].score = std::max(tr.slots[i].score, attn_mass);
                tr.slots[i].last_seen_step = tr.step;
                if (tr.slots[i].hits < 0xFFFFu) ++tr.slots[i].hits;
                const uint16_t kv_slot = tr.slots[i].kv_slot;
                for (uint32_t c = 0u; c < kHeadDim; ++c) {
                    dyn_k_[layer][kv_slot][c] = f32_to_f16_bits(k_f32[c]);
                    dyn_v_[layer][kv_slot][c] = f32_to_f16_bits(v_f32[c]);
                }
                heap_sift_down(tr, i);
                ++tr.updates;
                return true;
            }
        }

        // Free slot available: insert directly and sift up.
        if (tr.active_count < tr.k_cap) {
            const uint32_t idx = tr.active_count++;
            const uint16_t kv_slot = static_cast<uint16_t>(idx);
            tr.slots[idx].token_pos      = token_pos;
            tr.slots[idx].score          = attn_mass;
            tr.slots[idx].last_seen_step = tr.step;
            tr.slots[idx].hits           = 1u;
            tr.slots[idx].kv_slot        = kv_slot;
            for (uint32_t c = 0u; c < kHeadDim; ++c) {
                dyn_k_[layer][kv_slot][c] = f32_to_f16_bits(k_f32[c]);
                dyn_v_[layer][kv_slot][c] = f32_to_f16_bits(v_f32[c]);
            }
            heap_sift_up(tr, idx);
            ++tr.promotions;
            return true;
        }

        // Full: compare against min-heap root in O(1); evict in O(log K_s) if strictly stronger.
        if (attn_mass > tr.slots[0].score) {
            const uint16_t kv_slot = tr.slots[0].kv_slot;
            tr.slots[0].token_pos      = token_pos;
            tr.slots[0].score          = attn_mass;
            tr.slots[0].last_seen_step = tr.step;
            tr.slots[0].hits           = 1u;
            tr.slots[0].kv_slot        = kv_slot;
            for (uint32_t c = 0u; c < kHeadDim; ++c) {
                dyn_k_[layer][kv_slot][c] = f32_to_f16_bits(k_f32[c]);
                dyn_v_[layer][kv_slot][c] = f32_to_f16_bits(v_f32[c]);
            }
            heap_sift_down(tr, 0u);
            ++tr.evictions;
            ++tr.promotions;
            return true;
        }

        return false;
    }

    // Check if token_pos is currently anchored in BOS or dynamic slots.
    bool is_anchored(uint32_t layer, uint32_t token_pos) const noexcept {
        if (layer >= kDsaLayers) return false;
        const auto& tr = tracker_[layer];
        for (uint32_t s = 0u; s < kBosSinks; ++s) {
            if ((tr.bos_valid_mask & (1u << s)) != 0u && tr.bos_pos[s] == token_pos) {
                return true;
            }
        }
        for (uint32_t i = 0u; i < tr.active_count; ++i) {
            if (tr.slots[i].token_pos == token_pos) {
                return true;
            }
        }
        return false;
    }

    // Returns exact FP16-decoded K/V anchor pointers if token_pos is anchored.
    bool load_anchor_f32(uint32_t layer,
                         uint32_t token_pos,
                         std::span<float> out_k,
                         std::span<float> out_v) const noexcept {
        if (layer >= kDsaLayers || out_k.size() < kHeadDim || out_v.size() < kHeadDim) {
            return false;
        }
        const auto& tr = tracker_[layer];
        for (uint32_t s = 0u; s < kBosSinks; ++s) {
            if ((tr.bos_valid_mask & (1u << s)) != 0u && tr.bos_pos[s] == token_pos) {
                for (uint32_t c = 0u; c < kHeadDim; ++c) {
                    out_k[c] = f16_bits_to_f32(bos_k_[layer][s][c]);
                    out_v[c] = f16_bits_to_f32(bos_v_[layer][s][c]);
                }
                return true;
            }
        }
        for (uint32_t i = 0u; i < tr.active_count; ++i) {
            if (tr.slots[i].token_pos == token_pos) {
                const uint16_t kv_slot = tr.slots[i].kv_slot;
                for (uint32_t c = 0u; c < kHeadDim; ++c) {
                    out_k[c] = f16_bits_to_f32(dyn_k_[layer][kv_slot][c]);
                    out_v[c] = f16_bits_to_f32(dyn_v_[layer][kv_slot][c]);
                }
                return true;
            }
        }
        return false;
    }

    // Verify min-heap invariant (for diagnostics & unit tests).
    bool verify_heap_invariant(uint32_t layer) const noexcept {
        if (layer >= kDsaLayers) return false;
        const auto& tr = tracker_[layer];
        if (tr.active_count > tr.k_cap || tr.k_cap > KDynamic) return false;
        for (uint32_t i = 0u; i < tr.active_count; ++i) {
            if (tr.slots[i].kv_slot >= KDynamic) return false;
            const uint32_t l = 2u * i + 1u;
            const uint32_t r = 2u * i + 2u;
            if (l < tr.active_count && tr.slots[i].score > tr.slots[l].score) return false;
            if (r < tr.active_count && tr.slots[i].score > tr.slots[r].score) return false;
        }
        return true;
    }

    // Accumulate exact FP16 BOS + dynamic anchor contributions into online softmax state.
    void accumulate_anchors_online_softmax(uint32_t layer,
                                           std::span<const float> q_f32,
                                           float inv_sqrt_d,
                                           float& running_m,
                                           float& running_l,
                                           std::span<float> running_o) const noexcept {
        if (layer >= kDsaLayers || q_f32.size() < kHeadDim || running_o.size() < kHeadDim) {
            return;
        }
        auto step_anchor = [&](const uint16_t k_h[kHeadDim], const uint16_t v_h[kHeadDim]) noexcept {
            double dot = 0.0;
            for (uint32_t c = 0u; c < kHeadDim; ++c) {
                dot += static_cast<double>(q_f32[c]) * static_cast<double>(f16_bits_to_f32(k_h[c]));
            }
            const float logit = static_cast<float>(dot * static_cast<double>(inv_sqrt_d));
            const float new_m = std::max(running_m, logit);
            const float alpha = (running_m == -std::numeric_limits<float>::infinity())
                                    ? 0.0f
                                    : std::exp(running_m - new_m);
            const float p     = std::exp(logit - new_m);
            running_l = running_l * alpha + p;
            for (uint32_t c = 0u; c < kHeadDim; ++c) {
                running_o[c] = running_o[c] * alpha + p * f16_bits_to_f32(v_h[c]);
            }
            running_m = new_m;
        };

        const auto& tr = tracker_[layer];
        for (uint32_t s = 0u; s < kBosSinks; ++s) {
            if ((tr.bos_valid_mask & (1u << s)) != 0u) {
                step_anchor(bos_k_[layer][s], bos_v_[layer][s]);
            }
        }
        for (uint32_t i = 0u; i < tr.active_count; ++i) {
            const uint16_t kv_slot = tr.slots[i].kv_slot;
            step_anchor(dyn_k_[layer][kv_slot], dyn_v_[layer][kv_slot]);
        }
    }

    const SinkLayerTracker& tracker(uint32_t layer) const noexcept { return tracker_[layer]; }
    const float* ruiz_scale_ptr(uint32_t layer) const noexcept { return ruiz_k_scale_[layer]; }

private:
    static void heap_sift_up(SinkLayerTracker& tr, uint32_t i) noexcept {
        while (i > 0u) {
            const uint32_t p = (i - 1u) >> 1;
            if (tr.slots[i].score >= tr.slots[p].score) break;
            std::swap(tr.slots[i], tr.slots[p]);
            i = p;
        }
    }

    static void heap_sift_down(SinkLayerTracker& tr, uint32_t i) noexcept {
        while (true) {
            const uint32_t l = 2u * i + 1u;
            const uint32_t r = 2u * i + 2u;
            uint32_t smallest = i;
            if (l < tr.active_count && tr.slots[l].score < tr.slots[smallest].score) {
                smallest = l;
            }
            if (r < tr.active_count && tr.slots[r].score < tr.slots[smallest].score) {
                smallest = r;
            }
            if (smallest == i) break;
            std::swap(tr.slots[i], tr.slots[smallest]);
            i = smallest;
        }
    }

    uint16_t         bos_k_[kDsaLayers][kBosSinks][kHeadDim]{};
    uint16_t         bos_v_[kDsaLayers][kBosSinks][kHeadDim]{};
    uint16_t         dyn_k_[kDsaLayers][KDynamic][kHeadDim]{};
    uint16_t         dyn_v_[kDsaLayers][KDynamic][kHeadDim]{};
    float            ruiz_k_scale_[kDsaLayers][kHeadDim]{};
    SinkLayerTracker tracker_[kDsaLayers]{};
};

static_assert(sizeof(DualSinkFp16AnchorBank<4u>)  ==  80u * 1024u,
              "DualSinkFp16AnchorBank<4> must fit strictly in 80 KiB");
static_assert(sizeof(DualSinkFp16AnchorBank<8u>)  == 112u * 1024u,
              "DualSinkFp16AnchorBank<8> must fit strictly in 112 KiB");
static_assert(sizeof(DualSinkFp16AnchorBank<12u>) == 144u * 1024u,
              "DualSinkFp16AnchorBank<12> must fit strictly in 144 KiB");

// ===========================================================================
// Pillar 2A: OcuLinkAlpRdCodec (N113-H258A, 0-ULP Lossless FP16/BF16 Scales)
// ===========================================================================

struct AlpRdHeader {
    uint32_t magic     = 0x44525041u; // "APRD"
    uint32_t count     = 0u;
    uint32_t exc_count = 0u;
    uint8_t  mode      = 0u;          // 0 = RAW, 1 = ALP_RD
    uint8_t  left_bits = 0u;          // 0 (RAW) or [6..10]
    uint8_t  code_bits = 0u;          // [0..4] (dict_size <= 2^code_bits)
    uint8_t  dict_size = 0u;          // [0..16]
};
static_assert(sizeof(AlpRdHeader) == 16u, "AlpRdHeader must be 16 B");

struct AlpRdEncodeStats {
    size_t  raw_bytes        = 0u;
    size_t  encoded_bytes    = 0u;
    double  compression_ratio = 1.0;
    uint8_t mode             = 0u;
    uint8_t left_bits        = 0u;
    uint8_t code_bits        = 0u;
    uint8_t dict_size        = 0u;
    uint32_t exc_count       = 0u;
};

class OcuLinkAlpRdCodec {
public:
    static constexpr uint32_t kMagic        = 0x44525041u;
    static constexpr uint8_t  kModeRaw      = 0u;
    static constexpr uint8_t  kModeAlpRd    = 1u;
    static constexpr uint8_t  kMinLeftBits  = 6u;
    static constexpr uint8_t  kMaxLeftBits  = 10u;
    static constexpr uint8_t  kMaxDictSize  = 16u;

    static AlpRdEncodeStats encode(std::span<const uint16_t> input,
                                   std::vector<uint8_t>& out_buf) {
        const size_t n = input.size();
        const size_t raw_bytes = n * sizeof(uint16_t);
        AlpRdEncodeStats stats{};
        stats.raw_bytes = raw_bytes;

        if (n == 0u || n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            AlpRdHeader hdr{};
            hdr.count = static_cast<uint32_t>(n);
            out_buf.resize(sizeof(AlpRdHeader));
            std::memcpy(out_buf.data(), &hdr, sizeof(hdr));
            stats.encoded_bytes = out_buf.size();
            stats.compression_ratio = 1.0;
            return stats;
        }

        const bool use_u16_idx = (n <= 65536u);
        const size_t idx_bytes = use_u16_idx ? sizeof(uint16_t) : sizeof(uint32_t);
        const size_t raw_total = sizeof(AlpRdHeader) + raw_bytes;

        // Evaluate left_bits in [6..10] and dict_code_bits in [0..4] (dict_size <= 16).
        size_t   best_total     = raw_total;
        uint8_t  best_mode      = kModeRaw;
        uint8_t  best_left_bits = 0u;
        uint8_t  best_code_bits = 0u;
        uint8_t  best_dict_size = 0u;
        uint32_t best_exc_count = 0u;
        std::array<uint16_t, kMaxDictSize> best_dict{};

        std::array<uint32_t, 1024u> freq{};
        std::array<uint16_t, kMaxDictSize> top_sym{};
        std::array<uint32_t, kMaxDictSize> top_cnt{};

        for (uint8_t lb = kMinLeftBits; lb <= kMaxLeftBits; ++lb) {
            const uint8_t rb = static_cast<uint8_t>(16u - lb);
            const size_t num_buckets = size_t{1u} << lb;
            std::fill_n(freq.begin(), num_buckets, 0u);

            for (size_t i = 0u; i < n; ++i) {
                ++freq[input[i] >> rb];
            }

            // Select top-16 most frequent prefixes via bounded insertion sort.
            uint8_t found = 0u;
            for (size_t b = 0u; b < num_buckets; ++b) {
                const uint32_t c = freq[b];
                if (c == 0u) continue;
                if (found == kMaxDictSize && c <= top_cnt[kMaxDictSize - 1u]) continue;
                size_t pos = found < kMaxDictSize ? found++ : (kMaxDictSize - 1u);
                while (pos > 0u && c > top_cnt[pos - 1u]) {
                    top_cnt[pos] = top_cnt[pos - 1u];
                    top_sym[pos] = top_sym[pos - 1u];
                    --pos;
                }
                top_cnt[pos] = c;
                top_sym[pos] = static_cast<uint16_t>(b);
            }

            uint32_t cum_hits = 0u;
            for (uint8_t cb = 0u; cb <= 4u; ++cb) {
                const uint8_t dsz = std::min<uint8_t>(found, static_cast<uint8_t>(1u << cb));
                if (dsz == 0u) continue;
                cum_hits = 0u;
                for (uint8_t k = 0u; k < dsz; ++k) cum_hits += top_cnt[k];
                const uint32_t exc_cnt = static_cast<uint32_t>(n) - cum_hits;
                const size_t dict_bytes  = size_t{dsz} * sizeof(uint16_t);
                const size_t codes_bytes = (cb == 0u) ? 0u : ((n * size_t{cb} + 7u) / 8u);
                const size_t right_bytes = (n * size_t{rb} + 7u) / 8u;
                const size_t exc_bytes   = size_t{exc_cnt} * (idx_bytes + sizeof(uint16_t));
                const size_t total = sizeof(AlpRdHeader) + dict_bytes + codes_bytes + right_bytes + exc_bytes;
                if (total < best_total) {
                    best_total     = total;
                    best_mode      = kModeAlpRd;
                    best_left_bits = lb;
                    best_code_bits = cb;
                    best_dict_size = dsz;
                    best_exc_count = exc_cnt;
                    std::copy_n(top_sym.begin(), dsz, best_dict.begin());
                }
            }
        }

        out_buf.clear();
        out_buf.resize(best_total, 0u);

        AlpRdHeader hdr{};
        hdr.magic     = kMagic;
        hdr.count     = static_cast<uint32_t>(n);
        hdr.exc_count = best_exc_count;
        hdr.mode      = best_mode;
        hdr.left_bits = best_left_bits;
        hdr.code_bits = best_code_bits;
        hdr.dict_size = best_dict_size;
        std::memcpy(out_buf.data(), &hdr, sizeof(hdr));

        if (best_mode == kModeRaw) {
            std::memcpy(out_buf.data() + sizeof(hdr), input.data(), raw_bytes);
            stats.encoded_bytes     = out_buf.size();
            stats.compression_ratio = 1.0;
            stats.mode              = kModeRaw;
            return stats;
        }

        const uint8_t rb = static_cast<uint8_t>(16u - best_left_bits);
        const uint16_t rmask = static_cast<uint16_t>((1u << rb) - 1u);
        const size_t dict_bytes  = size_t{best_dict_size} * sizeof(uint16_t);
        const size_t codes_bytes = (best_code_bits == 0u) ? 0u : ((n * size_t{best_code_bits} + 7u) / 8u);
        const size_t right_bytes = (n * size_t{rb} + 7u) / 8u;

        uint8_t* ptr = out_buf.data() + sizeof(hdr);
        std::memcpy(ptr, best_dict.data(), dict_bytes);
        ptr += dict_bytes;
        uint8_t* codes_ptr = ptr;
        ptr += codes_bytes;
        uint8_t* rights_ptr = ptr;
        ptr += right_bytes;
        uint8_t* exc_pos_ptr = ptr;
        ptr += size_t{best_exc_count} * idx_bytes;
        uint8_t* exc_val_ptr = ptr;

        // Build O(1) prefix -> dictionary code LUT (stack-allocated, zero heap).
        std::array<int8_t, 1024u> lut{};
        lut.fill(-1);
        for (uint8_t k = 0u; k < best_dict_size; ++k) {
            lut[best_dict[k]] = static_cast<int8_t>(k);
        }

        // Pack right bits (fast specializations for common byte-aligned/6-bit widths).
        if (rb == 8u) {
            for (size_t i = 0u; i < n; ++i) {
                rights_ptr[i] = static_cast<uint8_t>(input[i] & 0xFFu);
            }
        } else {
            uint64_t bitbuf = 0u;
            uint32_t bitlen = 0u;
            size_t out_i = 0u;
            for (size_t i = 0u; i < n; ++i) {
                bitbuf |= uint64_t{static_cast<uint16_t>(input[i] & rmask)} << bitlen;
                bitlen += rb;
                while (bitlen >= 8u) {
                    rights_ptr[out_i++] = static_cast<uint8_t>(bitbuf & 0xFFu);
                    bitbuf >>= 8;
                    bitlen -= 8u;
                }
            }
            if (bitlen > 0u) {
                rights_ptr[out_i++] = static_cast<uint8_t>(bitbuf & 0xFFu);
            }
        }

        // Pack dictionary codes + record exact exceptions.
        uint32_t exc_i = 0u;
        if (best_code_bits == 0u) {
            for (size_t i = 0u; i < n; ++i) {
                const uint16_t v = input[i];
                if (lut[v >> rb] < 0) {
                    write_exc(exc_pos_ptr, exc_val_ptr, exc_i++, i, v, use_u16_idx);
                }
            }
        } else if (best_code_bits == 4u) {
            size_t i = 0u;
            size_t out_b = 0u;
            for (; i + 1u < n; i += 2u) {
                const uint16_t v0 = input[i];
                const uint16_t v1 = input[i + 1u];
                int8_t c0 = lut[v0 >> rb];
                int8_t c1 = lut[v1 >> rb];
                if (c0 < 0) {
                    write_exc(exc_pos_ptr, exc_val_ptr, exc_i++, i, v0, use_u16_idx);
                    c0 = 0;
                }
                if (c1 < 0) {
                    write_exc(exc_pos_ptr, exc_val_ptr, exc_i++, i + 1u, v1, use_u16_idx);
                    c1 = 0;
                }
                codes_ptr[out_b++] = static_cast<uint8_t>((c0 & 0x0F) | ((c1 & 0x0F) << 4));
            }
            if (i < n) {
                const uint16_t v0 = input[i];
                int8_t c0 = lut[v0 >> rb];
                if (c0 < 0) {
                    write_exc(exc_pos_ptr, exc_val_ptr, exc_i++, i, v0, use_u16_idx);
                    c0 = 0;
                }
                codes_ptr[out_b] = static_cast<uint8_t>(c0 & 0x0F);
            }
        } else {
            uint64_t bitbuf = 0u;
            uint32_t bitlen = 0u;
            size_t out_b = 0u;
            for (size_t i = 0u; i < n; ++i) {
                const uint16_t v = input[i];
                int8_t c = lut[v >> rb];
                if (c < 0) {
                    write_exc(exc_pos_ptr, exc_val_ptr, exc_i++, i, v, use_u16_idx);
                    c = 0;
                }
                bitbuf |= uint64_t{static_cast<uint32_t>(c)} << bitlen;
                bitlen += best_code_bits;
                while (bitlen >= 8u) {
                    codes_ptr[out_b++] = static_cast<uint8_t>(bitbuf & 0xFFu);
                    bitbuf >>= 8;
                    bitlen -= 8u;
                }
            }
            if (bitlen > 0u) {
                codes_ptr[out_b] = static_cast<uint8_t>(bitbuf & 0xFFu);
            }
        }

        stats.encoded_bytes     = out_buf.size();
        stats.compression_ratio = static_cast<double>(raw_bytes) /
                                  static_cast<double>(std::max<size_t>(1u, out_buf.size()));
        stats.mode              = best_mode;
        stats.left_bits         = best_left_bits;
        stats.code_bits         = best_code_bits;
        stats.dict_size         = best_dict_size;
        stats.exc_count         = exc_i;
        return stats;
    }

    static bool decode(std::span<const uint8_t> encoded,
                       std::vector<uint16_t>& out_values) {
        if (encoded.size() < sizeof(AlpRdHeader)) return false;
        AlpRdHeader hdr{};
        std::memcpy(&hdr, encoded.data(), sizeof(hdr));
        if (hdr.magic != kMagic) return false;

        const size_t n = hdr.count;
        if (hdr.mode == kModeRaw) {
            const size_t needed = sizeof(AlpRdHeader) + n * sizeof(uint16_t);
            if (encoded.size() != needed) return false;
            out_values.resize(n);
            if (n > 0u) {
                std::memcpy(out_values.data(), encoded.data() + sizeof(hdr), n * sizeof(uint16_t));
            }
            return true;
        }

        if (hdr.mode != kModeAlpRd) return false;
        if (hdr.left_bits < kMinLeftBits || hdr.left_bits > kMaxLeftBits) return false;
        if (hdr.code_bits > 4u || hdr.dict_size == 0u || hdr.dict_size > kMaxDictSize) return false;
        if (hdr.dict_size > (1u << hdr.code_bits)) return false;
        if (hdr.exc_count > hdr.count) return false;

        const uint8_t rb = static_cast<uint8_t>(16u - hdr.left_bits);
        const bool use_u16_idx = (n <= 65536u);
        const size_t idx_bytes = use_u16_idx ? sizeof(uint16_t) : sizeof(uint32_t);

        const size_t dict_bytes  = size_t{hdr.dict_size} * sizeof(uint16_t);
        const size_t codes_bytes = (hdr.code_bits == 0u) ? 0u : ((n * size_t{hdr.code_bits} + 7u) / 8u);
        const size_t right_bytes = (n * size_t{rb} + 7u) / 8u;
        const size_t exc_bytes   = size_t{hdr.exc_count} * (idx_bytes + sizeof(uint16_t));
        const size_t needed      = sizeof(AlpRdHeader) + dict_bytes + codes_bytes + right_bytes + exc_bytes;
        if (encoded.size() != needed) return false;

        const uint8_t* ptr = encoded.data() + sizeof(hdr);
        std::array<uint16_t, kMaxDictSize> shifted_dict{};
        for (uint8_t k = 0u; k < hdr.dict_size; ++k) {
            uint16_t d = 0u;
            std::memcpy(&d, ptr + size_t{k} * 2u, 2u);
            shifted_dict[k] = static_cast<uint16_t>(d << rb);
        }
        ptr += dict_bytes;
        const uint8_t* codes_ptr = ptr;
        ptr += codes_bytes;
        const uint8_t* rights_ptr = ptr;
        ptr += right_bytes;
        const uint8_t* exc_pos_ptr = ptr;
        ptr += size_t{hdr.exc_count} * idx_bytes;
        const uint8_t* exc_val_ptr = ptr;

        out_values.resize(n);
        uint16_t* dst = out_values.data();

        // Fast-path specializations (100% branch-minimized for >100M scales/s).
        if (rb == 8u && hdr.code_bits == 4u) {
            size_t i = 0u;
            size_t cb = 0u;
            for (; i + 1u < n; i += 2u) {
                const uint8_t packed = codes_ptr[cb++];
                dst[i]      = static_cast<uint16_t>(shifted_dict[packed & 0x0Fu] | rights_ptr[i]);
                dst[i + 1u] = static_cast<uint16_t>(shifted_dict[packed >> 4]    | rights_ptr[i + 1u]);
            }
            if (i < n) {
                dst[i] = static_cast<uint16_t>(shifted_dict[codes_ptr[cb] & 0x0Fu] | rights_ptr[i]);
            }
        } else if (rb == 6u && hdr.code_bits == 4u) {
            size_t i = 0u;
            size_t ri = 0u;
            size_t ci = 0u;
            for (; i + 3u < n; i += 4u, ri += 3u, ci += 2u) {
                const uint32_t rv = uint32_t{rights_ptr[ri]}
                                  | (uint32_t{rights_ptr[ri + 1u]} << 8)
                                  | (uint32_t{rights_ptr[ri + 2u]} << 16);
                const uint8_t c01 = codes_ptr[ci];
                const uint8_t c23 = codes_ptr[ci + 1u];
                dst[i]      = static_cast<uint16_t>(shifted_dict[c01 & 0x0Fu] | (rv & 0x3Fu));
                dst[i + 1u] = static_cast<uint16_t>(shifted_dict[c01 >> 4]    | ((rv >> 6) & 0x3Fu));
                dst[i + 2u] = static_cast<uint16_t>(shifted_dict[c23 & 0x0Fu] | ((rv >> 12) & 0x3Fu));
                dst[i + 3u] = static_cast<uint16_t>(shifted_dict[c23 >> 4]    | ((rv >> 18) & 0x3Fu));
            }
            uint64_t rbuf = 0u;
            uint32_t rlen = 0u;
            uint64_t cbuf = 0u;
            uint32_t clen = 0u;
            for (; i < n; ++i) {
                while (rlen < 6u && ri < right_bytes) {
                    rbuf |= uint64_t{rights_ptr[ri++]} << rlen;
                    rlen += 8u;
                }
                while (clen < 4u && ci < codes_bytes) {
                    cbuf |= uint64_t{codes_ptr[ci++]} << clen;
                    clen += 8u;
                }
                dst[i] = static_cast<uint16_t>(shifted_dict[cbuf & 0x0Fu] | (rbuf & 0x3Fu));
                rbuf >>= 6; rlen -= 6u;
                cbuf >>= 4; clen -= 4u;
            }
        } else if (hdr.code_bits == 0u) {
            const uint16_t base = shifted_dict[0];
            if (rb == 8u) {
                for (size_t i = 0u; i < n; ++i) {
                    dst[i] = static_cast<uint16_t>(base | rights_ptr[i]);
                }
            } else {
                const uint32_t rmask = (1u << rb) - 1u;
                uint64_t rbuf = 0u;
                uint32_t rlen = 0u;
                size_t ri = 0u;
                for (size_t i = 0u; i < n; ++i) {
                    while (rlen < rb && ri < right_bytes) {
                        rbuf |= uint64_t{rights_ptr[ri++]} << rlen;
                        rlen += 8u;
                    }
                    dst[i] = static_cast<uint16_t>(base | static_cast<uint16_t>(rbuf & rmask));
                    rbuf >>= rb; rlen -= rb;
                }
            }
        } else {
            const uint32_t rmask = (1u << rb) - 1u;
            const uint32_t cmask = (1u << hdr.code_bits) - 1u;
            uint64_t rbuf = 0u;
            uint32_t rlen = 0u;
            uint64_t cbuf = 0u;
            uint32_t clen = 0u;
            size_t ri = 0u;
            size_t ci = 0u;
            for (size_t i = 0u; i < n; ++i) {
                while (rlen < rb && ri < right_bytes) {
                    rbuf |= uint64_t{rights_ptr[ri++]} << rlen;
                    rlen += 8u;
                }
                while (clen < hdr.code_bits && ci < codes_bytes) {
                    cbuf |= uint64_t{codes_ptr[ci++]} << clen;
                    clen += 8u;
                }
                const uint32_t code = static_cast<uint32_t>(cbuf & cmask);
                if (code >= hdr.dict_size) return false;
                dst[i] = static_cast<uint16_t>(shifted_dict[code] | static_cast<uint16_t>(rbuf & rmask));
                rbuf >>= rb; rlen -= rb;
                cbuf >>= hdr.code_bits; clen -= hdr.code_bits;
            }
        }

        // Exact 0-ULP exception patch.
        for (uint32_t e = 0u; e < hdr.exc_count; ++e) {
            uint32_t pos = 0u;
            if (use_u16_idx) {
                uint16_t p16 = 0u;
                std::memcpy(&p16, exc_pos_ptr + size_t{e} * 2u, 2u);
                pos = p16;
            } else {
                std::memcpy(&pos, exc_pos_ptr + size_t{e} * 4u, 4u);
            }
            if (pos >= n) return false;
            uint16_t raw_val = 0u;
            std::memcpy(&raw_val, exc_val_ptr + size_t{e} * 2u, 2u);
            dst[pos] = raw_val;
        }
        return true;
    }

private:
    static void write_exc(uint8_t* pos_ptr,
                          uint8_t* val_ptr,
                          uint32_t exc_idx,
                          size_t pos,
                          uint16_t raw_val,
                          bool use_u16_idx) noexcept {
        if (use_u16_idx) {
            const uint16_t p16 = static_cast<uint16_t>(pos);
            std::memcpy(pos_ptr + size_t{exc_idx} * 2u, &p16, 2u);
        } else {
            const uint32_t p32 = static_cast<uint32_t>(pos);
            std::memcpy(pos_ptr + size_t{exc_idx} * 4u, &p32, 4u);
        }
        std::memcpy(val_ptr + size_t{exc_idx} * 2u, &raw_val, 2u);
    }
};

// ===========================================================================
// Pillar 2B: MstepAppendCoalescer (N113-H258A, 64-B ABI-Preserving)
// ===========================================================================

struct CommittedStepRecord {
    uint32_t batch_size = 1u; // B concurrent sequences
    uint32_t m_drafted  = 4u; // M drafted tokens per step
    uint32_t n_accepted = 0u; // accepted draft tokens in [0, m_drafted - 1]
    uint32_t base_pos   = 0u;
};

struct CoalescedChunkDesc {
    AppendChunkHdr hdr{};                // exact 64-byte pro7_ipc_protocol ABI (n_skv=0, pad=0)
    uint32_t       layer_count   = 0u;   // layers coalesced (kDsaLayers=8)
    uint32_t       n_tokens      = 0u;   // tokens per layer (<= kMaxAppendChunkTokens)
    uint64_t       wire_bytes    = 0u;   // exact align64 payload bytes
    uint64_t       scale_bytes_saved = 0u; // bytes saved when ALP_RD scales enabled
};

struct CoalescerStats {
    uint64_t steps_observed           = 0u;
    uint64_t drafted_tokens_total     = 0u; // sum(B * M)
    uint64_t committed_tokens_total   = 0u; // sum(B * (n_acc + 1))
    uint64_t speculative_dropped      = 0u; // drafted - committed
    uint64_t truncate_rpcs_eliminated = 0u; // rollbacks avoided (commit-only)

    uint64_t coalesced_rpcs           = 0u;
    uint64_t coalesced_wire_bytes     = 0u; // exact K4V2 + IdxI4 + pin + 64B hdr ABI bytes
    uint64_t coalesced_alprd_bytes    = 0u; // coalesced_wire_bytes minus measured ALP_RD scale savings

    uint64_t naive_k4v2_rpcs          = 0u; // per-layer, per-step, speculative + truncate RPCs
    uint64_t naive_k4v2_wire_bytes    = 0u; // uncoalesced speculative K4V2 + IdxI4 + pin + 64B hdr
    uint64_t naive_fp16_rpcs          = 0u; // same RPC count as naive_k4v2
    uint64_t naive_fp16_wire_bytes    = 0u; // uncoalesced speculative FP16 K/V (1024 B) + IdxI4 (72 B)

    double rpc_reduction_vs_naive() const noexcept {
        return coalesced_rpcs == 0u ? 1.0
             : static_cast<double>(naive_k4v2_rpcs) / static_cast<double>(coalesced_rpcs);
    }
    double wire_reduction_vs_k4v2_naive() const noexcept {
        return coalesced_wire_bytes == 0u ? 1.0
             : static_cast<double>(naive_k4v2_wire_bytes) / static_cast<double>(coalesced_wire_bytes);
    }
    double wire_reduction_vs_fp16_naive() const noexcept {
        return coalesced_alprd_bytes == 0u ? 1.0
             : static_cast<double>(naive_fp16_wire_bytes) / static_cast<double>(coalesced_alprd_bytes);
    }
};

class MstepAppendCoalescer {
public:
    explicit MstepAppendCoalescer(uint32_t max_buffered_tokens = kMaxAppendChunkTokens,
                                  uint32_t layer_count = kDsaLayers) noexcept
        : max_buffered_tokens_(std::clamp<uint32_t>(max_buffered_tokens, 1u, kMaxAppendChunkTokens)),
          layer_count_(layer_count > 0u ? layer_count : kDsaLayers) {}

    void reset() noexcept {
        buffered_tokens_ = 0u;
        buffered_steps_  = 0u;
        stats_           = CoalescerStats{};
        flushed_chunks_.clear();
    }

    // Record one verified speculative-decode step. ONLY committed rows (n_acc + 1)
    // are buffered; rejected draft rows never touch the OCuLink wire!
    void record_committed_step(const CommittedStepRecord& rec,
                               uint64_t alprd_scale_bytes_saved_per_tok_layer = 0ull) noexcept {
        const uint32_t b = std::max(1u, rec.batch_size);
        const uint32_t m = std::max(1u, rec.m_drafted);
        const uint32_t committed_per_seq = std::min<uint32_t>(m, rec.n_accepted + 1u);
        const uint64_t drafted_rows   = uint64_t{b} * uint64_t{m};
        const uint64_t committed_rows = uint64_t{b} * uint64_t{committed_per_seq};
        const uint64_t dropped_rows   = drafted_rows - committed_rows;
        const bool     had_rollback   = (committed_per_seq < m);

        ++stats_.steps_observed;
        stats_.drafted_tokens_total   += drafted_rows;
        stats_.committed_tokens_total += committed_rows;
        stats_.speculative_dropped    += dropped_rows;

        // Naive uncoalesced per-layer speculative append + rollback truncate RPCs.
        const uint64_t append_rpcs_this_step = uint64_t{layer_count_} * uint64_t{b};
        const uint64_t trunc_rpcs_this_step  = had_rollback ? (uint64_t{layer_count_} * uint64_t{b}) : 0ull;
        stats_.truncate_rpcs_eliminated += trunc_rpcs_this_step;
        stats_.naive_k4v2_rpcs += append_rpcs_this_step + trunc_rpcs_this_step;
        stats_.naive_fp16_rpcs += append_rpcs_this_step + trunc_rpcs_this_step;

        const uint64_t naive_k4v2_per_seq_layer = append_payload_bytes(m, 0u, false);
        const uint64_t naive_fp16_per_seq_layer =
            sizeof(AppendChunkHdr) +
            align_up_u64(uint64_t{m} * kFp16KvRowBytes, 64ull) +
            align_up_u64(uint64_t{m} * kIdxI4RowBytes, 64ull) +
            align_up_u64((uint64_t{m} + 7ull) / 8ull, 64ull);
        const uint64_t trunc_hdr_bytes = had_rollback ? sizeof(AppendChunkHdr) : 0ull;

        stats_.naive_k4v2_wire_bytes +=
            uint64_t{layer_count_} * uint64_t{b} * (naive_k4v2_per_seq_layer + trunc_hdr_bytes);
        stats_.naive_fp16_wire_bytes +=
            uint64_t{layer_count_} * uint64_t{b} * (naive_fp16_per_seq_layer + trunc_hdr_bytes);

        buffered_tokens_ += committed_rows;
        ++buffered_steps_;
        buffered_alprd_savings_ += committed_rows * uint64_t{layer_count_} *
                                   alprd_scale_bytes_saved_per_tok_layer;

        while (buffered_tokens_ >= max_buffered_tokens_) {
            emit_chunk(max_buffered_tokens_);
        }
    }

    // Flush any remaining committed tokens into aligned 64-B chunks.
    void flush() {
        while (buffered_tokens_ > 0u) {
            const uint32_t n = static_cast<uint32_t>(
                std::min<uint64_t>(buffered_tokens_, max_buffered_tokens_));
            emit_chunk(n);
        }
        buffered_steps_ = 0u;
    }

    // Measure actual per-layer ALP_RD scale compression on representative FP16 scales
    // and flush buffered chunks using the real encoded byte savings (0% fake factors).
    AlpRdEncodeStats flush_with_measured_scales(std::span<const uint16_t> scale_block) {
        std::vector<uint8_t> tmp;
        const AlpRdEncodeStats enc = OcuLinkAlpRdCodec::encode(scale_block, tmp);
        if (buffered_tokens_ > 0u && enc.raw_bytes > enc.encoded_bytes) {
            buffered_alprd_savings_ += static_cast<uint64_t>(enc.raw_bytes - enc.encoded_bytes);
        }
        flush();
        return enc;
    }

    // Per-layer variant matching kDsaLayers=8 x chunk_tokens (4096) layout.
    double flush_with_measured_layer_scales(std::span<const uint16_t> scale_block,
                                            uint32_t n_layers) {
        if (n_layers == 0u || scale_block.empty()) {
            flush();
            return 1.0;
        }
        const size_t per_layer = scale_block.size() / n_layers;
        size_t total_raw = 0u;
        size_t total_enc = 0u;
        std::vector<uint8_t> tmp;
        for (uint32_t l = 0u; l < n_layers; ++l) {
            const auto slice = scale_block.subspan(size_t{l} * per_layer, per_layer);
            const AlpRdEncodeStats enc = OcuLinkAlpRdCodec::encode(slice, tmp);
            total_raw += enc.raw_bytes;
            total_enc += enc.encoded_bytes;
        }
        if (buffered_tokens_ > 0u && total_raw > total_enc) {
            buffered_alprd_savings_ += static_cast<uint64_t>(total_raw - total_enc);
        }
        flush();
        return total_enc == 0u ? 1.0 : static_cast<double>(total_raw) / static_cast<double>(total_enc);
    }

    uint64_t buffered_tokens() const noexcept { return buffered_tokens_; }
    uint32_t buffered_steps()  const noexcept { return buffered_steps_; }
    const CoalescerStats& stats() const noexcept { return stats_; }
    const std::vector<CoalescedChunkDesc>& flushed_chunks() const noexcept { return flushed_chunks_; }

private:
    void emit_chunk(uint32_t n_tok) {
        const uint64_t per_layer_bytes = append_payload_bytes(n_tok, 0u, false);
        const uint64_t total_bytes     = uint64_t{layer_count_} * per_layer_bytes;
        const uint64_t max_savings     = (buffered_tokens_ > 0u)
                                             ? std::min<uint64_t>(buffered_alprd_savings_,
                                                                    buffered_alprd_savings_ * n_tok / buffered_tokens_)
                                             : 0ull;
        const uint64_t clamped_savings = std::min<uint64_t>(max_savings, total_bytes > 64ull ? (total_bytes - 64ull) : 0ull);

        CoalescedChunkDesc desc{};
        desc.hdr.n_tok         = n_tok;
        desc.hdr.n_skv         = 0u;
        desc.layer_count       = layer_count_;
        desc.n_tokens          = n_tok;
        desc.wire_bytes        = total_bytes;
        desc.scale_bytes_saved = clamped_savings;
        flushed_chunks_.push_back(desc);

        // One coalesced multi-layer RPC chunk across all kDsaLayers = 8 layers.
        ++stats_.coalesced_rpcs;
        stats_.coalesced_wire_bytes  += total_bytes;
        stats_.coalesced_alprd_bytes += (total_bytes - clamped_savings);

        buffered_tokens_        -= n_tok;
        buffered_alprd_savings_ -= clamped_savings;
    }

    uint32_t max_buffered_tokens_    = kMaxAppendChunkTokens;
    uint32_t layer_count_            = kDsaLayers;
    uint64_t buffered_tokens_        = 0u;
    uint32_t buffered_steps_         = 0u;
    uint64_t buffered_alprd_savings_ = 0ull;
    CoalescerStats stats_{};
    std::vector<CoalescedChunkDesc> flushed_chunks_{};
};

} // namespace hf::nemochonk::w153b
