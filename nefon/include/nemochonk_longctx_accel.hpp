#pragma once

// nemochonk_longctx_accel.hpp
// Paket #6 Long-Context (1M -> 8M) Three-Pillar Accelerator (header-only C++20, stdlib only).
//
// Components:
//   A) SuccessorInjectionTracker  (0 MiB VRAM, causal copy-chain recall recovery, recall_mono)
//   B) SidCacheWorkingSet         (2.25 MiB K_ext=4096 + top-256 norm pins + 1-Lipschitz 0-FN gate + M=4 KV dedup)
//   C) SplitOrvqCertPruner        (504.7 MiB <= 512 MiB @ 8M, B=3 orthogonal bands, signed-w_h 0-FN cert pruning)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <vector>

namespace hf::nemochonk::longctx_accel {

// ============================================================================
// Component A: SuccessorInjectionTracker
// ============================================================================
class SuccessorInjectionTracker {
public:
    static constexpr size_t kMaxPointers = 12;
    static constexpr size_t kDefaultNumLayers = 8;
    static constexpr size_t kDefaultSharpHeads = 39;

    struct Stats {
        uint64_t injected_unique = 0;
        uint64_t hit_count = 0;
        uint64_t dead_reckon_steps = 0;
    };

    explicit SuccessorInjectionTracker(size_t num_layers = kDefaultNumLayers,
                                       size_t sharp_heads_per_layer = kDefaultSharpHeads,
                                       size_t max_pointers = kMaxPointers)
        : num_layers_(num_layers),
          sharp_heads_per_layer_(sharp_heads_per_layer),
          max_pointers_(std::min(max_pointers, kMaxPointers)),
          pointers_(num_layers * sharp_heads_per_layer) {}

    void reset() {
        for (auto& head_ptrs : pointers_) {
            head_ptrs.clear();
        }
        stats_ = {};
        last_injected_by_layer_.clear();
    }

    void reset_layer(size_t layer) {
        if (layer >= num_layers_) return;
        for (size_t h = 0; h < sharp_heads_per_layer_; ++h) {
            pointers_[index(layer, h)].clear();
        }
        if (layer < last_injected_by_layer_.size()) {
            last_injected_by_layer_[layer].clear();
        }
    }

    // Record peak token indices observed for (layer, head) in the current wave.
    // Keeps up to max_pointers_ most recent distinct positions.
    // Also increments hit_count when a peak matches a previously injected candidate.
    void record_wave_peaks(size_t layer, size_t head, const std::vector<uint32_t>& top_positions) {
        if (layer >= num_layers_ || head >= sharp_heads_per_layer_ || max_pointers_ == 0) {
            return;
        }
        auto& head_ptrs = pointers_[index(layer, head)];

        const std::unordered_set<uint32_t>* prev_injected =
            (layer < last_injected_by_layer_.size() && !last_injected_by_layer_[layer].empty())
                ? &last_injected_by_layer_[layer]
                : nullptr;

        for (uint32_t pos : top_positions) {
            if (prev_injected != nullptr && prev_injected->contains(pos)) {
                ++stats_.hit_count;
            }
            auto it = std::find(head_ptrs.begin(), head_ptrs.end(), pos);
            if (it != head_ptrs.end()) {
                // Refresh recency by moving to back.
                head_ptrs.erase(it);
            } else if (head_ptrs.size() >= max_pointers_) {
                head_ptrs.erase(head_ptrs.begin());
            }
            head_ptrs.push_back(pos);
        }
    }

    // Inject valid causal successors [p*, min(seq_len - 1, p* + eff_w)] (where eff_w = max(window_w, wave_m)),
    // or bidirectional [max(0, p* - eff_w), min(seq_len - 1, p* + eff_w)] when bidirectional == true.
    // Preserves ALL existing_candidates (recall_mono invariant: existing_candidates subseteq out_merged)
    // and strictly deduplicates out_merged.
    void inject_candidates(size_t layer,
                           uint32_t wave_m,
                           uint32_t window_w,
                           uint32_t seq_len,
                           const std::vector<uint32_t>& existing_candidates,
                           std::vector<uint32_t>& out_merged,
                           bool bidirectional = false) {
        out_merged.clear();
        if (layer >= num_layers_) {
            std::unordered_set<uint32_t> seen;
            seen.reserve(existing_candidates.size() * 2 + 1);
            for (uint32_t c : existing_candidates) {
                if (seen.insert(c).second) {
                    out_merged.push_back(c);
                }
            }
            return;
        }

        const uint32_t eff_w = std::max(window_w, wave_m);

        std::unordered_set<uint32_t> seen;
        seen.reserve(existing_candidates.size() * 2 + sharp_heads_per_layer_ * max_pointers_ + 16);

        // Preserve every existing sketch candidate first (recall_mono).
        out_merged.reserve(existing_candidates.size() + 64);
        for (uint32_t c : existing_candidates) {
            if (seen.insert(c).second) {
                out_merged.push_back(c);
            }
        }

        if (last_injected_by_layer_.size() < num_layers_) {
            last_injected_by_layer_.resize(num_layers_);
        }
        auto& layer_injected = last_injected_by_layer_[layer];
        layer_injected.clear();

        if (seq_len == 0) {
            return;
        }

        bool any_active_pointer = false;
        uint64_t new_injected = 0;

        const uint32_t max_pos = seq_len - 1;
        for (size_t h = 0; h < sharp_heads_per_layer_; ++h) {
            const auto& head_ptrs = pointers_[index(layer, h)];
            for (uint32_t p : head_ptrs) {
                if (p > max_pos) {
                    continue;
                }
                any_active_pointer = true;
                const uint32_t lo = bidirectional ? ((p > eff_w) ? (p - eff_w) : 0u) : p;
                const uint32_t room = max_pos - p;
                const uint32_t hi = p + std::min(eff_w, room);

                for (uint32_t cand = lo; cand <= hi; ++cand) {
                    layer_injected.insert(cand);
                    if (seen.insert(cand).second) {
                        out_merged.push_back(cand);
                        ++new_injected;
                    }
                    if (cand == max_pos) {
                        break; // guard against uint32_t wrap when max_pos == UINT32_MAX
                    }
                }
            }
        }

        if (any_active_pointer) {
            ++stats_.dead_reckon_steps;
        }
        stats_.injected_unique += new_injected;
    }

    const std::vector<uint32_t>& tracked_peaks(size_t layer, size_t head) const {
        static const std::vector<uint32_t> kEmpty;
        if (layer >= num_layers_ || head >= sharp_heads_per_layer_) {
            return kEmpty;
        }
        return pointers_[index(layer, head)];
    }

    Stats stats() const { return stats_; }
    size_t num_layers() const { return num_layers_; }
    size_t sharp_heads_per_layer() const { return sharp_heads_per_layer_; }
    size_t max_pointers() const { return max_pointers_; }

private:
    size_t index(size_t layer, size_t head) const {
        return layer * sharp_heads_per_layer_ + head;
    }

    size_t num_layers_ = kDefaultNumLayers;
    size_t sharp_heads_per_layer_ = kDefaultSharpHeads;
    size_t max_pointers_ = kMaxPointers;
    std::vector<std::vector<uint32_t>> pointers_;
    std::vector<std::unordered_set<uint32_t>> last_injected_by_layer_;
    Stats stats_{};
};

// ============================================================================
// Component B: SidCacheWorkingSet
// ============================================================================
class SidCacheWorkingSet {
public:
    static constexpr size_t kNumHeads = 4;
    static constexpr size_t kHeadDim = 128;
    static constexpr size_t kMaxExtEntries = 4096;
    static constexpr size_t kTopNormPins = 256;
    static constexpr size_t kDefaultNumLayers = 8;
    // 2.25 MiB = 4096 * 576 bytes (K_ext working set footprint target)
    static constexpr size_t kTargetWorkingSetBytes = 2359296;

    using QueryVec = std::array<std::array<float, kHeadDim>, kNumHeads>;
    using WeightVec = std::array<float, kNumHeads>;

    struct LayerState {
        std::vector<uint32_t> cached_indices;     // <= kMaxExtEntries (4096)
        std::vector<uint32_t> pinned_norm_ids;    // <= kTopNormPins (256)
        float tau_ext = 0.0f;                     // max score outside W_t
        float r_max_outside = 0.0f;               // max key L2 norm outside W_t (after pinning top-256)
        QueryVec q_0{};
        WeightVec w_0{};
        bool initialized = false;
    };

    explicit SidCacheWorkingSet(size_t num_layers = kDefaultNumLayers)
        : layers_(num_layers) {}

    void configure_layer(size_t layer,
                         const std::vector<uint32_t>& cached_indices,
                         const std::vector<uint32_t>& pinned_norm_ids,
                         float tau_ext,
                         float r_max_outside,
                         const QueryVec& q_0,
                         const WeightVec& w_0) {
        if (layer >= layers_.size()) return;
        LayerState& st = layers_[layer];

        st.cached_indices.clear();
        st.cached_indices.reserve(std::min(cached_indices.size(), kMaxExtEntries));
        for (size_t i = 0; i < cached_indices.size() && i < kMaxExtEntries; ++i) {
            st.cached_indices.push_back(cached_indices[i]);
        }

        st.pinned_norm_ids.clear();
        st.pinned_norm_ids.reserve(std::min(pinned_norm_ids.size(), kTopNormPins));
        for (size_t i = 0; i < pinned_norm_ids.size() && i < kTopNormPins; ++i) {
            st.pinned_norm_ids.push_back(pinned_norm_ids[i]);
        }

        st.tau_ext = tau_ext;
        st.r_max_outside = r_max_outside;
        st.q_0 = q_0;
        st.w_0 = w_0;
        st.initialized = std::isfinite(tau_ext) && std::isfinite(r_max_outside) && (r_max_outside >= 0.0f);
    }

    // Convenience overload for layer 0.
    void configure(const std::vector<uint32_t>& cached_indices,
                   const std::vector<uint32_t>& pinned_norm_ids,
                   float tau_ext,
                   float r_max_outside,
                   const QueryVec& q_0,
                   const WeightVec& w_0) {
        configure_layer(0, cached_indices, pinned_norm_ids, tau_ext, r_max_outside, q_0, w_0);
    }

    // Exact 1-Lipschitz constant (computed in double precision for safety):
    //   L_m = sum_{h=0..3} ( |w_{m,h}| * ||q_{m,h} - q_{0,h}||_2
    //                      + |w_{m,h} - w_{0,h}| * ||q_{0,h}||_2 )
    double compute_lipschitz_L(size_t layer, const QueryVec& q_m, const WeightVec& w_m) const {
        if (layer >= layers_.size() || !layers_[layer].initialized) {
            return std::numeric_limits<double>::infinity();
        }
        const LayerState& st = layers_[layer];
        double total = 0.0;

        for (size_t h = 0; h < kNumHeads; ++h) {
            const double wm = static_cast<double>(w_m[h]);
            const double w0 = static_cast<double>(st.w_0[h]);
            if (!std::isfinite(wm) || !std::isfinite(w0)) {
                return std::numeric_limits<double>::infinity();
            }

            double diff_sq = 0.0;
            double q0_sq = 0.0;
            for (size_t d = 0; d < kHeadDim; ++d) {
                const double qm_d = static_cast<double>(q_m[h][d]);
                const double q0_d = static_cast<double>(st.q_0[h][d]);
                if (!std::isfinite(qm_d) || !std::isfinite(q0_d)) {
                    return std::numeric_limits<double>::infinity();
                }
                const double diff = qm_d - q0_d;
                diff_sq += diff * diff;
                q0_sq += q0_d * q0_d;
            }
            const double diff_norm = std::sqrt(diff_sq);
            const double q0_norm = std::sqrt(q0_sq);
            total += std::abs(wm) * diff_norm + std::abs(wm - w0) * q0_norm;
        }
        return total;
    }

    double compute_lipschitz_L(const QueryVec& q_m, const WeightVec& w_m) const {
        return compute_lipschitz_L(0, q_m, w_m);
    }

    // Fail-closed exact 0-FN gate:
    //   returns true ONLY when tau_2048_in_W > tau_ext + L_m * r_max_outside
    // Proven by Lean sid_cache_zero_fn_exact.
    bool can_skip_full_scan(size_t layer,
                            float tau_2048_in_W,
                            const QueryVec& q_m,
                            const WeightVec& w_m) const {
        if (layer >= layers_.size() || !layers_[layer].initialized) {
            return false;
        }
        if (!std::isfinite(tau_2048_in_W)) {
            return false;
        }
        const LayerState& st = layers_[layer];
        if (!std::isfinite(st.tau_ext) || !std::isfinite(st.r_max_outside) || st.r_max_outside < 0.0f) {
            return false;
        }

        const double L_m = compute_lipschitz_L(layer, q_m, w_m);
        if (!std::isfinite(L_m)) {
            return false;
        }

        // Apply tiny upward rounding guard in double so IEEE-754 rounding never causes a FN.
        constexpr double kEpsGuard = 1.0 + 1e-12;
        const double rhs = static_cast<double>(st.tau_ext) +
                           (L_m * static_cast<double>(st.r_max_outside)) * kEpsGuard;
        return static_cast<double>(tau_2048_in_W) > rhs;
    }

    bool can_skip_full_scan(float tau_2048_in_W, const QueryVec& q_m, const WeightVec& w_m) const {
        return can_skip_full_scan(0, tau_2048_in_W, q_m, w_m);
    }

    // Deduplicate overlapping topK indices across an M-token verify wave so each
    // kv_host row is staged across PCIe at most ONCE per wave.
    // out_unique_fetch_ids is sorted ascending for coalesced DMA reads.
    // out_reuse_ratio = 1.0 - (unique_count / total_requests) in [0.0, 1.0].
    static void plan_wave_kv_dedup(const std::vector<std::vector<uint32_t>>& wave_topk_lists,
                                   std::vector<uint32_t>& out_unique_fetch_ids,
                                   double& out_reuse_ratio) {
        out_unique_fetch_ids.clear();
        size_t total_requests = 0;
        for (const auto& list : wave_topk_lists) {
            total_requests += list.size();
        }
        if (total_requests == 0) {
            out_reuse_ratio = 0.0;
            return;
        }

        out_unique_fetch_ids.reserve(total_requests);
        for (const auto& list : wave_topk_lists) {
            out_unique_fetch_ids.insert(out_unique_fetch_ids.end(), list.begin(), list.end());
        }
        std::sort(out_unique_fetch_ids.begin(), out_unique_fetch_ids.end());
        auto new_end = std::unique(out_unique_fetch_ids.begin(), out_unique_fetch_ids.end());
        out_unique_fetch_ids.erase(new_end, out_unique_fetch_ids.end());

        const size_t unique_count = out_unique_fetch_ids.size();
        out_reuse_ratio = 1.0 - (static_cast<double>(unique_count) / static_cast<double>(total_requests));
    }

    const LayerState& layer_state(size_t layer) const { return layers_.at(layer); }
    size_t num_layers() const { return layers_.size(); }

private:
    std::vector<LayerState> layers_;
};

// ============================================================================
// Component C: SplitOrvqCertPruner
// ============================================================================
class SplitOrvqCertPruner {
public:
    static constexpr size_t kNumLayers = 8;
    static constexpr size_t kNumHeads = 4;
    static constexpr size_t kHeadDim = 128;
    static constexpr size_t kNumBands = 3;

    // Asymmetric Core v6 8-layer VRAM budget (bytes per token)
    static constexpr std::array<uint8_t, kNumLayers> kLayerBytesPerToken = {
        9, 10, 9, 6, 6, 7, 7, 9
    };
    static constexpr size_t kTotalBytesPerToken = 63;
    static constexpr double kCodebookMiB = 0.69;
    static constexpr double kMaxVramBudgetMiB = 512.0;
    static constexpr uint64_t k8MTokens = 8ULL * 1024ULL * 1024ULL;

    // B=3 orthogonal spectral bands: [0,16), [16,48), [48,128)
    static constexpr std::array<size_t, kNumBands + 1> kBandBounds = {0, 16, 48, 128};

    // Higham rounding error constant gamma_128 = 128*u / (1 - 128*u), u = 2^-24
    static constexpr double kUnitRoundoffF32 = 1.0 / 16777216.0; // 2^-24
    static constexpr double kGamma128 = (128.0 * kUnitRoundoffF32) / (1.0 - 128.0 * kUnitRoundoffF32);

    using QueryVec = std::array<std::array<float, kHeadDim>, kNumHeads>;
    using WeightVec = std::array<float, kNumHeads>;
    using ScoreVec = std::array<float, kNumHeads>;
    using BandResidualVec = std::array<float, kNumBands>;

    static constexpr size_t total_bytes_per_token() {
        size_t sum = 0;
        for (uint8_t b : kLayerBytesPerToken) {
            sum += b;
        }
        return sum;
    }

    static constexpr double vram_mib_at_tokens(uint64_t tokens) {
        const double data_mib =
            (static_cast<double>(total_bytes_per_token()) * static_cast<double>(tokens)) /
            (1024.0 * 1024.0);
        return data_mib + kCodebookMiB;
    }

    static constexpr bool fits_8m_budget() {
        return vram_mib_at_tokens(k8MTokens) <= kMaxVramBudgetMiB;
    }

    // IEEE-754 upward-rounded FP8 (E4M3FN) ceiling bound.
    // Guaranteed: fp8_ceil_bound(r) >= r for every finite r (never underestimates!).
    // Max finite E4M3FN = 448.0f; NaN/Inf or r > 448.0f -> +inf (fail-closed).
    static float fp8_ceil_bound(float r) {
        if (!std::isfinite(r)) {
            return std::numeric_limits<float>::infinity();
        }
        if (r <= 0.0f) {
            return 0.0f;
        }
        constexpr float kFp8Max = 448.0f;
        if (r > kFp8Max) {
            return std::numeric_limits<float>::infinity();
        }

        constexpr float kMinNormal = 1.0f / 64.0f; // 2^-6
        float result = 0.0f;
        if (r < kMinNormal) {
            // Subnormal range: exact step is 2^-9 = 1/512
            const double scaled = std::ceil(static_cast<double>(r) * 512.0);
            result = static_cast<float>(scaled / 512.0);
        } else {
            // Normal E4M3: 3 mantissa bits -> 16 steps in frexp [0.5, 1.0)
            int exp = 0;
            const double frac = std::frexp(static_cast<double>(r), &exp);
            const double q = std::ceil(frac * 16.0) / 16.0;
            result = static_cast<float>(std::ldexp(q, exp));
        }

        if (result < r) {
            result = std::nextafter(result, std::numeric_limits<float>::infinity());
        }
        if (result > kFp8Max) {
            return std::numeric_limits<float>::infinity();
        }
        return result;
    }

    // Exact signed-w_h certified upper bound for 4-head ReLU-DSA score:
    //   delta_h = sum_{b=0..2} ||q_{h,b}||_2 * r_ceil[b] + gamma_128 * ||q_h||_2 * ||k_hat||_2
    //   S_ub    = sum_{w_h >= 0} w_h * ReLU(d_hat_h + delta_h)
    //           + sum_{w_h < 0}  w_h * ReLU(d_hat_h - delta_h)
    static double compute_certified_upper_bound(const QueryVec& q,
                                                const WeightVec& w,
                                                const ScoreVec& d_hat,
                                                const BandResidualVec& r_ceil,
                                                float k_hat_norm) {
        if (!std::isfinite(k_hat_norm) || k_hat_norm < 0.0f) {
            return std::numeric_limits<double>::infinity();
        }
        for (size_t b = 0; b < kNumBands; ++b) {
            if (!std::isfinite(r_ceil[b]) || r_ceil[b] < 0.0f) {
                return std::numeric_limits<double>::infinity();
            }
        }

        double s_ub = 0.0;
        const double khat_n = static_cast<double>(k_hat_norm);

        for (size_t h = 0; h < kNumHeads; ++h) {
            const double wh = static_cast<double>(w[h]);
            const double dh = static_cast<double>(d_hat[h]);
            if (!std::isfinite(wh) || !std::isfinite(dh)) {
                return std::numeric_limits<double>::infinity();
            }

            double q_sq_total = 0.0;
            double band_term = 0.0;
            for (size_t b = 0; b < kNumBands; ++b) {
                double q_sq_b = 0.0;
                for (size_t d = kBandBounds[b]; d < kBandBounds[b + 1]; ++d) {
                    const double qd = static_cast<double>(q[h][d]);
                    if (!std::isfinite(qd)) {
                        return std::numeric_limits<double>::infinity();
                    }
                    q_sq_b += qd * qd;
                }
                q_sq_total += q_sq_b;
                band_term += std::sqrt(q_sq_b) * static_cast<double>(r_ceil[b]);
            }

            const double q_norm = std::sqrt(q_sq_total);
            const double delta_h = band_term + kGamma128 * q_norm * khat_n;

            if (wh >= 0.0) {
                const double relu_hi = std::max(0.0, dh + delta_h);
                s_ub += wh * relu_hi;
            } else {
                const double relu_lo = std::max(0.0, dh - delta_h);
                s_ub += wh * relu_lo;
            }
        }

        // One-ULP upward step to guarantee rounding can never underestimate S_ub.
        if (std::isfinite(s_ub)) {
            s_ub = std::nextafter(s_ub, std::numeric_limits<double>::infinity());
        }
        return s_ub;
    }

    // Fail-closed certified pruning decision: returns true ONLY when S_ub < tau_k.
    static bool can_safely_prune(double s_ub, double tau_k) {
        if (!std::isfinite(s_ub) || !std::isfinite(tau_k)) {
            return false;
        }
        return s_ub < tau_k;
    }
};

} // namespace hf::nemochonk::longctx_accel
