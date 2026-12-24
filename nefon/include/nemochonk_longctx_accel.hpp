#pragma once

// nemochonk_longctx_accel.hpp
// Paket #6/#7 Long-Context (1M -> 8M) Accelerator (header-only C++20, stdlib only).
//
// Components:
//   A) SuccessorInjectionTracker   (0 MiB VRAM, causal copy-chain recall recovery, recall_mono)
//   B) SidCacheWorkingSet          (2.25 MiB K_ext=4096 + top-256 norm pins + 1-Lipschitz 0-FN gate + M=4 KV dedup)
//   C) SplitOrvqCertPruner         (504.7 MiB <= 512 MiB @ 8M, B=3 legacy + B*=4 {3,9,28,88} spectral DP,
//                                   feasible-pruned 16-pattern joint signed-ReLU 0-FN cert pruning)
//   D) CausalContentBucketScreener (Paket #7 P6, M_c = sqrt(L) causal buckets, 0 future leakage, 0 FN)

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
// Component B2 (Opus 5.6 Section 5.3): SubsetNorm15Bound
// ============================================================================
// Exact 0-FN block upper bound over 4 ReLU-DSA heads using a SINGLE (c_b, R_b)
// summary per 256-token block (Lean: P3_subset_bound, P3_subset_block_bound).
//
// Instead of summing 4 separate norms sum_h |w_h| * ||q_h||_2 * R_b, evaluates
// the 15 non-empty subsets S subseteq {0,1,2,3}, S != empty (plus g(empty)=0):
//   g(S) = sum_{h in S} w_h * (q_h . c_b) + ||sum_{h in S} w_h * q_h||_2 * R_b
// and reduces head-by-head with negative weights FIRST (innermost min, then
// outermost max) so positive-head max and negative-head min form the tightest
// valid max-min bound from (c_b, R_b).
//
// Zero heap allocations in hot path; 100% compatible with existing helpers.
class SubsetNorm15Bound {
public:
    static constexpr size_t kNumHeads = 4;
    static constexpr size_t kHeadDim = 128;
    static constexpr size_t kBlockSize = 256;
    static constexpr size_t kNumSubsets = 16;
    static constexpr size_t kNumNonEmptySubsets = 15;

    static constexpr double kUnitRoundoffF32 = 1.0 / 16777216.0; // 2^-24
    static constexpr double kGamma128 =
        (128.0 * kUnitRoundoffF32) / (1.0 - 128.0 * kUnitRoundoffF32);

    using QueryVec = std::array<std::array<float, kHeadDim>, kNumHeads>;
    using WeightVec = std::array<float, kNumHeads>;

    struct BlockSummary {
        std::array<float, kHeadDim> center{}; // c_b
        float radius = 0.0f;                  // R_b (upward-rounded max ||k - c_b||_2)
        float center_norm = 0.0f;             // ||c_b||_2 (upward-rounded)
        float scale_min = 1.0f;               // min key scale in block (>= 0 for certified skip)
        float scale_max = 1.0f;               // max key scale in block
    };

    struct PreparedQuery {
        QueryVec q{};
        WeightVec w{};
        // subset_norms[mask - 1] = ||sum_{h : (mask >> h) & 1} w_h * q_h||_2 (upward-rounded)
        std::array<double, kNumNonEmptySubsets> subset_norms{};
        std::array<double, kNumHeads> head_norms{}; // ||q_h||_2 (upward-rounded)
        double weighted_norm_sum = 0.0;             // sum_h |w_h| * ||q_h||_2 (upward-rounded)
        // Negative weights first (innermost min), then non-negative weights (outermost max).
        std::array<uint8_t, kNumHeads> reduction_order{0, 1, 2, 3};
        bool valid = false;
    };

    static PreparedQuery prepare_query(const QueryVec& q, const WeightVec& w) noexcept {
        PreparedQuery pq{};
        pq.q = q;
        pq.w = w;

        double wn_sum = 0.0;
        for (size_t h = 0; h < kNumHeads; ++h) {
            const double wh = static_cast<double>(w[h]);
            if (!std::isfinite(wh)) {
                pq.valid = false;
                return pq;
            }
            double sq = 0.0;
            for (size_t d = 0; d < kHeadDim; ++d) {
                const double qd = static_cast<double>(q[h][d]);
                if (!std::isfinite(qd)) {
                    pq.valid = false;
                    return pq;
                }
                sq += qd * qd;
            }
            const double hn = round_up_f64(std::sqrt(sq) * (1.0 + 1e-13));
            if (!std::isfinite(hn)) {
                pq.valid = false;
                return pq;
            }
            pq.head_norms[h] = hn;
            wn_sum += std::abs(wh) * hn;
        }
        pq.weighted_norm_sum = round_up_f64(wn_sum * (1.0 + 1e-13));
        if (!std::isfinite(pq.weighted_norm_sum)) {
            pq.valid = false;
            return pq;
        }

        // Compute the 15 non-empty subset norms ||sum_{h in S} w_h * q_h||_2.
        for (size_t mask = 1; mask < kNumSubsets; ++mask) {
            double n2 = 0.0;
            for (size_t d = 0; d < kHeadDim; ++d) {
                double acc = 0.0;
                for (size_t h = 0; h < kNumHeads; ++h) {
                    if ((mask >> h) & 1u) {
                        acc += static_cast<double>(w[h]) * static_cast<double>(q[h][d]);
                    }
                }
                n2 += acc * acc;
            }
            const double sn = round_up_f64(std::sqrt(n2) * (1.0 + 1e-13));
            if (!std::isfinite(sn)) {
                pq.valid = false;
                return pq;
            }
            pq.subset_norms[mask - 1] = sn;
        }

        // Order: negative weights first (innermost min), non-negative after (outermost max).
        size_t o = 0;
        for (size_t h = 0; h < kNumHeads; ++h) {
            if (w[h] < 0.0f) {
                pq.reduction_order[o++] = static_cast<uint8_t>(h);
            }
        }
        for (size_t h = 0; h < kNumHeads; ++h) {
            if (!(w[h] < 0.0f)) {
                pq.reduction_order[o++] = static_cast<uint8_t>(h);
            }
        }

        pq.valid = true;
        return pq;
    }

    // Build a single (c_b, R_b) summary for up to kBlockSize keys (float row-major [count][128]).
    static BlockSummary build_block_summary(const float* keys_row_major,
                                            size_t count,
                                            const float* scales = nullptr) noexcept {
        BlockSummary s{};
        if (keys_row_major == nullptr || count == 0) {
            s.radius = std::numeric_limits<float>::infinity();
            s.center_norm = std::numeric_limits<float>::infinity();
            s.scale_min = 0.0f;
            s.scale_max = 0.0f;
            return s;
        }

        std::array<double, kHeadDim> mean{};
        float smin = std::numeric_limits<float>::infinity();
        float smax = -std::numeric_limits<float>::infinity();

        for (size_t i = 0; i < count; ++i) {
            const float* k = keys_row_major + i * kHeadDim;
            for (size_t d = 0; d < kHeadDim; ++d) {
                const double kd = static_cast<double>(k[d]);
                if (!std::isfinite(kd)) {
                    s.radius = std::numeric_limits<float>::infinity();
                    s.center_norm = std::numeric_limits<float>::infinity();
                    return s;
                }
                mean[d] += kd;
            }
            const float sc = scales ? scales[i] : 1.0f;
            if (!std::isfinite(sc)) {
                s.radius = std::numeric_limits<float>::infinity();
                s.center_norm = std::numeric_limits<float>::infinity();
                return s;
            }
            smin = std::min(smin, sc);
            smax = std::max(smax, sc);
        }

        const double inv_n = 1.0 / static_cast<double>(count);
        double c_sq = 0.0;
        for (size_t d = 0; d < kHeadDim; ++d) {
            s.center[d] = static_cast<float>(mean[d] * inv_n);
            const double cd = static_cast<double>(s.center[d]);
            c_sq += cd * cd;
        }
        s.center_norm = ceil_f32(std::sqrt(c_sq) * (1.0 + 1e-13));

        // Measure radius strictly against the stored float center c_b.
        double max_r2 = 0.0;
        for (size_t i = 0; i < count; ++i) {
            const float* k = keys_row_major + i * kHeadDim;
            double r2 = 0.0;
            for (size_t d = 0; d < kHeadDim; ++d) {
                const double diff = static_cast<double>(k[d]) - static_cast<double>(s.center[d]);
                r2 += diff * diff;
            }
            if (r2 > max_r2) {
                max_r2 = r2;
            }
        }
        s.radius = ceil_f32(std::sqrt(max_r2) * (1.0 + 1e-12));
        s.scale_min = smin;
        s.scale_max = smax;
        return s;
    }

    // Build a single (c_b, R_b) summary for INT4 keys stored as int8_t in [-8, 7],
    // matching packet8_avx512_indexer.hpp's 1/16-step quantized center layout.
    static BlockSummary build_block_summary_i8(const int8_t* keys_row_major,
                                               size_t count,
                                               const float* scales = nullptr) noexcept {
        BlockSummary s{};
        if (keys_row_major == nullptr || count == 0) {
            s.radius = std::numeric_limits<float>::infinity();
            s.center_norm = std::numeric_limits<float>::infinity();
            s.scale_min = 0.0f;
            s.scale_max = 0.0f;
            return s;
        }

        std::array<double, kHeadDim> mean{};
        float smin = std::numeric_limits<float>::infinity();
        float smax = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < count; ++i) {
            const int8_t* k = keys_row_major + i * kHeadDim;
            for (size_t d = 0; d < kHeadDim; ++d) {
                mean[d] += static_cast<double>(k[d]);
            }
            const float sc = scales ? scales[i] : 1.0f;
            if (!std::isfinite(sc)) {
                s.radius = std::numeric_limits<float>::infinity();
                s.center_norm = std::numeric_limits<float>::infinity();
                return s;
            }
            smin = std::min(smin, sc);
            smax = std::max(smax, sc);
        }

        const double inv_n = 1.0 / static_cast<double>(count);
        double c_sq = 0.0;
        for (size_t d = 0; d < kHeadDim; ++d) {
            const long q_c = std::lround(mean[d] * inv_n * 16.0);
            const long clamped = std::max(-128L, std::min(127L, q_c));
            const float cd = static_cast<float>(clamped) * (1.0f / 16.0f);
            s.center[d] = cd;
            c_sq += static_cast<double>(cd) * static_cast<double>(cd);
        }
        s.center_norm = ceil_f32(std::sqrt(c_sq) * (1.0 + 1e-13));

        double max_r2 = 0.0;
        for (size_t i = 0; i < count; ++i) {
            const int8_t* k = keys_row_major + i * kHeadDim;
            double r2 = 0.0;
            for (size_t d = 0; d < kHeadDim; ++d) {
                const double diff = static_cast<double>(k[d]) - static_cast<double>(s.center[d]);
                r2 += diff * diff;
            }
            if (r2 > max_r2) {
                max_r2 = r2;
            }
        }
        s.radius = ceil_f32(std::sqrt(max_r2) * (1.0 + 1e-12));
        s.scale_min = smin;
        s.scale_max = smax;
        return s;
    }

    // Core 15-subset upper bound given precomputed head dot products x[h] = q_h . c_b.
    static double upper_bound_from_dots(const std::array<double, kNumHeads>& head_dots,
                                        float radius,
                                        float center_norm,
                                        float scale_min,
                                        float scale_max,
                                        const PreparedQuery& pq,
                                        bool fp32_score_guard = true) noexcept {
        if (!pq.valid ||
            !std::isfinite(radius) || radius < 0.0f ||
            !std::isfinite(center_norm) || center_norm < 0.0f ||
            !std::isfinite(scale_min) || !std::isfinite(scale_max) ||
            scale_min > scale_max || scale_min < 0.0f) {
            return std::numeric_limits<double>::infinity();
        }
        double abs_lin_sum = 0.0;
        for (size_t h = 0; h < kNumHeads; ++h) {
            if (!std::isfinite(head_dots[h])) {
                return std::numeric_limits<double>::infinity();
            }
            abs_lin_sum += std::abs(static_cast<double>(pq.w[h]) * head_dots[h]);
        }

        const double r = static_cast<double>(radius);
        const double cn = static_cast<double>(center_norm);
        const double dot_guard_factor = fp32_score_guard ? kGamma128 : 1e-12;
        const double global_guard =
            dot_guard_factor * pq.weighted_norm_sum * (cn + r) +
            1e-12 * abs_lin_sum + 1e-30;

        std::array<double, kNumSubsets> g{};
        g[0] = 0.0; // Empty subset S = {} contributes exact 0.
        for (size_t mask = 1; mask < kNumSubsets; ++mask) {
            double lin = 0.0;
            for (size_t h = 0; h < kNumHeads; ++h) {
                if ((mask >> h) & 1u) {
                    lin += static_cast<double>(pq.w[h]) * head_dots[h];
                }
            }
            g[mask] = lin + pq.subset_norms[mask - 1] * r;
            if (!std::isfinite(g[mask])) {
                return std::numeric_limits<double>::infinity();
            }
        }

        // Reduce head-by-head: negative weights first (innermost min), then non-negative (outermost max).
        size_t active_bits = (1u << kNumHeads) - 1u;
        for (size_t i = 0; i < kNumHeads; ++i) {
            const size_t h = pq.reduction_order[i];
            const size_t bit = size_t{1} << h;
            const bool is_neg = (pq.w[h] < 0.0f);
            for (size_t mask = 0; mask < kNumSubsets; ++mask) {
                if ((mask & active_bits) == mask && (mask & bit) == 0) {
                    const double a = g[mask];
                    const double b = g[mask | bit];
                    g[mask] = is_neg ? std::min(a, b) : std::max(a, b);
                }
            }
            active_bits &= ~bit;
        }

        // Also compute per-head bound from the same head_dots so 1-2 ULP FP64
        // summation order differences can never leave subset_ub > per_head_ub.
        double per_head_u = 0.0;
        for (size_t h = 0; h < kNumHeads; ++h) {
            const double wh = static_cast<double>(pq.w[h]);
            const double delta = pq.head_norms[h] * r;
            if (wh >= 0.0) {
                per_head_u += wh * std::max(0.0, head_dots[h] + delta);
            } else {
                per_head_u += wh * std::max(0.0, head_dots[h] - delta);
            }
        }
        const double best_u = std::min(g[0], per_head_u);
        return apply_scale_upper_bound(best_u + global_guard, scale_min, scale_max);
    }

    static std::array<double, kNumHeads> compute_head_dots(const BlockSummary& blk,
                                                           const PreparedQuery& pq) noexcept {
        std::array<double, kNumHeads> head_dots{};
        for (size_t h = 0; h < kNumHeads; ++h) {
            double acc = 0.0;
            for (size_t d = 0; d < kHeadDim; ++d) {
                acc += static_cast<double>(pq.q[h][d]) * static_cast<double>(blk.center[d]);
            }
            head_dots[h] = acc;
        }
        return head_dots;
    }

    static double per_head_sum_from_dots(const std::array<double, kNumHeads>& head_dots,
                                         double r,
                                         const PreparedQuery& pq) noexcept {
        double total = 0.0;
        for (size_t h = 0; h < kNumHeads; ++h) {
            const double wh = static_cast<double>(pq.w[h]);
            const double delta = pq.head_norms[h] * r;
            if (wh >= 0.0) {
                total += wh * std::max(0.0, head_dots[h] + delta);
            } else {
                total += wh * std::max(0.0, head_dots[h] - delta);
            }
        }
        return total;
    }

    static double upper_bound(const BlockSummary& blk,
                              const PreparedQuery& pq,
                              bool fp32_score_guard = true) noexcept {
        if (!pq.valid) {
            return std::numeric_limits<double>::infinity();
        }
        const auto head_dots = compute_head_dots(blk, pq);
        const double ub_sub = upper_bound_from_dots(
            head_dots, blk.radius, blk.center_norm, blk.scale_min, blk.scale_max, pq, fp32_score_guard);
        const double ub_ph = per_head_upper_bound(blk, pq, fp32_score_guard);
        return std::min(ub_sub, ub_ph);
    }

    // Naive per-head sum-of-norms baseline: sum_h w_h * relu(q_h . c_b + ||q_h|| * R_b)
    // (negative heads use relu(q_h . c_b - ||q_h|| * R_b)).
    // Uses the exact same head_dots & global rounding guard so subset UB <= per-head UB always holds.
    static double per_head_upper_bound(const BlockSummary& blk,
                                       const PreparedQuery& pq,
                                       bool fp32_score_guard = true) noexcept {
        if (!pq.valid ||
            !std::isfinite(blk.radius) || blk.radius < 0.0f ||
            !std::isfinite(blk.center_norm) || blk.center_norm < 0.0f ||
            !std::isfinite(blk.scale_min) || !std::isfinite(blk.scale_max) ||
            blk.scale_min > blk.scale_max || blk.scale_min < 0.0f) {
            return std::numeric_limits<double>::infinity();
        }
        const auto head_dots = compute_head_dots(blk, pq);
        const double r = static_cast<double>(blk.radius);
        const double cn = static_cast<double>(blk.center_norm);
        double abs_lin_sum = 0.0;
        for (size_t h = 0; h < kNumHeads; ++h) {
            abs_lin_sum += std::abs(static_cast<double>(pq.w[h]) * head_dots[h]);
        }
        const double total = per_head_sum_from_dots(head_dots, r, pq);
        const double dot_guard_factor = fp32_score_guard ? kGamma128 : 1e-12;
        const double global_guard =
            dot_guard_factor * pq.weighted_norm_sum * (cn + r) +
            1e-12 * abs_lin_sum + 1e-30;
        return apply_scale_upper_bound(total + global_guard, blk.scale_min, blk.scale_max);
    }

    // Fail-closed certified block skip predicate (0 False Negatives).
    static bool can_skip_block(const BlockSummary& blk,
                               const PreparedQuery& pq,
                               double tau_k,
                               bool fp32_score_guard = true) noexcept {
        if (!std::isfinite(tau_k)) {
            return false;
        }
        const double ub = upper_bound(blk, pq, fp32_score_guard);
        return std::isfinite(ub) && (ub < tau_k);
    }

    static double exact_relu_score(const QueryVec& q,
                                   const WeightVec& w,
                                   const float* key,
                                   float scale = 1.0f) noexcept {
        double total = 0.0;
        for (size_t h = 0; h < kNumHeads; ++h) {
            double dot = 0.0;
            for (size_t d = 0; d < kHeadDim; ++d) {
                dot += static_cast<double>(q[h][d]) * static_cast<double>(key[d]);
            }
            if (dot > 0.0) {
                total += static_cast<double>(w[h]) * dot;
            }
        }
        return total * static_cast<double>(scale);
    }

private:
    static double round_up_f64(double v) noexcept {
        return std::isfinite(v) ? std::nextafter(v, std::numeric_limits<double>::infinity()) : v;
    }

    static float ceil_f32(double v) noexcept {
        if (!std::isfinite(v)) {
            return std::numeric_limits<float>::infinity();
        }
        float out = static_cast<float>(v);
        if (static_cast<double>(out) < v) {
            out = std::nextafter(out, std::numeric_limits<float>::infinity());
        }
        return out;
    }

    static double apply_scale_upper_bound(double u, float scale_min, float scale_max) noexcept {
        if (!std::isfinite(u)) {
            return std::numeric_limits<double>::infinity();
        }
        const double scaled = (u >= 0.0)
            ? (u * static_cast<double>(scale_max))
            : (u * static_cast<double>(scale_min));
        return round_up_f64(scaled);
    }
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

    // ------------------------------------------------------------------------
    // R12-1 Opus 5.6: B=3 Exact 63-Bit Codebook Layout {16, 8, 104}
    // ------------------------------------------------------------------------
    // Enables 6 x 8-bit codebooks = 48b indices + 15b header = 63b exact budget,
    // dropping candidate survival rate from 34.11% -> 12.85% while keeping
    // legacy kBandBounds {0, 16, 48, 128} untouched for backward compatibility.
    struct SpectralBand3Layout {
        static constexpr size_t kNumBands = 3;
        static constexpr size_t kHeadDim = SplitOrvqCertPruner::kHeadDim;
        static constexpr std::array<size_t, kNumBands> kBandWidths = {16, 8, 104};
        static constexpr std::array<size_t, kNumBands + 1> kBandBounds = {0, 16, 24, 128};
        static constexpr size_t kNumCodebooks = 6;
        static constexpr size_t kBitsPerCodebook = 8;
        static constexpr size_t kCodebookIndexBits = kNumCodebooks * kBitsPerCodebook; // 48b
        static constexpr size_t kMetaBits = 15;                                      // 15b
        static constexpr size_t kTotalBits = kCodebookIndexBits + kMetaBits;         // 63b exact

        using ResidualVec = std::array<float, kNumBands>;

        static constexpr bool is_valid() noexcept {
            if (kBandBounds[0] != 0 || kBandBounds[kNumBands] != kHeadDim) {
                return false;
            }
            if (kCodebookIndexBits != 48 || kTotalBits != 63) {
                return false;
            }
            size_t sum = 0;
            for (size_t b = 0; b < kNumBands; ++b) {
                if (kBandWidths[b] == 0) {
                    return false;
                }
                if (kBandBounds[b + 1] <= kBandBounds[b] ||
                    (kBandBounds[b + 1] - kBandBounds[b]) != kBandWidths[b]) {
                    return false;
                }
                sum += kBandWidths[b];
            }
            return sum == kHeadDim;
        }

        // Exact 3-band residual L2 norms ||r_b||_2 accumulated in double precision,
        // rounded UP to float (and optionally FP8 E4M3FN ceiling) so bounds stay 0-FN.
        static ResidualVec compute_band_residual_norms(
            const std::array<float, kHeadDim>& residual,
            bool apply_fp8_ceil = true) noexcept {
            ResidualVec out{};
            for (size_t b = 0; b < kNumBands; ++b) {
                double sq = 0.0;
                bool finite = true;
                for (size_t d = kBandBounds[b]; d < kBandBounds[b + 1]; ++d) {
                    const double v = static_cast<double>(residual[d]);
                    if (!std::isfinite(v)) {
                        finite = false;
                        break;
                    }
                    sq += v * v;
                }
                if (!finite || !std::isfinite(sq)) {
                    out[b] = std::numeric_limits<float>::infinity();
                    continue;
                }
                const double exact_norm = std::sqrt(sq);
                float r_f32 = static_cast<float>(exact_norm);
                if (static_cast<double>(r_f32) < exact_norm) {
                    r_f32 = std::nextafter(r_f32, std::numeric_limits<float>::infinity());
                }
                out[b] = apply_fp8_ceil ? SplitOrvqCertPruner::fp8_ceil_bound(r_f32) : r_f32;
            }
            return out;
        }

        // Exact 3-band per-head error bound:
        //   delta_h = sum_{b=0..2} ||q_{h,b}||_2 * r_band[b] + gamma_128 * ||q_h||_2 * ||k_hat||_2
        static double accumulate_head_error_bound(
            const std::array<float, kHeadDim>& q_h,
            const ResidualVec& r_band,
            float k_hat_norm) noexcept {
            if (!std::isfinite(k_hat_norm) || k_hat_norm < 0.0f) {
                return std::numeric_limits<double>::infinity();
            }
            double q_sq_total = 0.0;
            double band_term = 0.0;
            for (size_t b = 0; b < kNumBands; ++b) {
                if (!std::isfinite(r_band[b]) || r_band[b] < 0.0f) {
                    return std::numeric_limits<double>::infinity();
                }
                double q_sq_b = 0.0;
                for (size_t d = kBandBounds[b]; d < kBandBounds[b + 1]; ++d) {
                    const double qd = static_cast<double>(q_h[d]);
                    if (!std::isfinite(qd)) {
                        return std::numeric_limits<double>::infinity();
                    }
                    q_sq_b += qd * qd;
                }
                q_sq_total += q_sq_b;
                band_term += std::sqrt(q_sq_b) * static_cast<double>(r_band[b]);
            }
            const double q_norm = std::sqrt(q_sq_total);
            const double delta_h = band_term + kGamma128 * q_norm * static_cast<double>(k_hat_norm);
            return std::isfinite(delta_h) ? delta_h : std::numeric_limits<double>::infinity();
        }

        // 3-band signed-w_h certified upper bound (0 FN).
        static double compute_certified_upper_bound(
            const QueryVec& q,
            const WeightVec& w,
            const ScoreVec& d_hat,
            const ResidualVec& r_ceil,
            float k_hat_norm) noexcept {
            double s_ub = 0.0;
            for (size_t h = 0; h < kNumHeads; ++h) {
                const double wh = static_cast<double>(w[h]);
                const double dh = static_cast<double>(d_hat[h]);
                if (!std::isfinite(wh) || !std::isfinite(dh)) {
                    return std::numeric_limits<double>::infinity();
                }
                const double delta_h = accumulate_head_error_bound(q[h], r_ceil, k_hat_norm);
                if (!std::isfinite(delta_h)) {
                    return std::numeric_limits<double>::infinity();
                }
                if (wh >= 0.0) {
                    s_ub += wh * std::max(0.0, dh + delta_h);
                } else {
                    s_ub += wh * std::max(0.0, dh - delta_h);
                }
            }
            if (std::isfinite(s_ub)) {
                s_ub = std::nextafter(s_ub, std::numeric_limits<double>::infinity());
            }
            return s_ub;
        }
    };

    using Band3CompactResidualVec = SpectralBand3Layout::ResidualVec;

    // ------------------------------------------------------------------------
    // Paket #7 Upgrade A: B*=4 Exponential Spectral Band DP Layout {3,9,28,88}
    // ------------------------------------------------------------------------
    // For D=128, kappa=150, reduces max within-band condition number from
    // 17.52 (fixed {16,32,80}) down to 3.24 ({3,9,28,88}) — 5.4x tighter!
    struct SpectralBand4Layout {
        static constexpr size_t kNumBands = 4;
        static constexpr size_t kHeadDim = SplitOrvqCertPruner::kHeadDim;
        static constexpr std::array<size_t, kNumBands> kBandWidths = {3, 9, 28, 88};
        static constexpr std::array<size_t, kNumBands + 1> kBandBounds = {0, 3, 12, 40, 128};

        using ResidualVec = std::array<float, kNumBands>;

        static constexpr bool is_valid() noexcept {
            if (kBandBounds[0] != 0 || kBandBounds[kNumBands] != kHeadDim) {
                return false;
            }
            size_t sum = 0;
            for (size_t b = 0; b < kNumBands; ++b) {
                if (kBandWidths[b] == 0) {
                    return false;
                }
                if (kBandBounds[b + 1] <= kBandBounds[b] ||
                    (kBandBounds[b + 1] - kBandBounds[b]) != kBandWidths[b]) {
                    return false;
                }
                sum += kBandWidths[b];
            }
            return sum == kHeadDim;
        }

        // Exact 4-band residual L2 norms ||r_b||_2 accumulated in double precision,
        // rounded UP to float (and optionally FP8 E4M3FN ceiling) so bounds stay 0-FN.
        static ResidualVec compute_band_residual_norms(
            const std::array<float, kHeadDim>& residual,
            bool apply_fp8_ceil = true) noexcept {
            ResidualVec out{};
            for (size_t b = 0; b < kNumBands; ++b) {
                double sq = 0.0;
                bool finite = true;
                for (size_t d = kBandBounds[b]; d < kBandBounds[b + 1]; ++d) {
                    const double v = static_cast<double>(residual[d]);
                    if (!std::isfinite(v)) {
                        finite = false;
                        break;
                    }
                    sq += v * v;
                }
                if (!finite || !std::isfinite(sq)) {
                    out[b] = std::numeric_limits<float>::infinity();
                    continue;
                }
                const double exact_norm = std::sqrt(sq);
                float r_f32 = static_cast<float>(exact_norm);
                if (static_cast<double>(r_f32) < exact_norm) {
                    r_f32 = std::nextafter(r_f32, std::numeric_limits<float>::infinity());
                }
                out[b] = apply_fp8_ceil ? SplitOrvqCertPruner::fp8_ceil_bound(r_f32) : r_f32;
            }
            return out;
        }

        // Exact 4-band per-head error bound:
        //   delta_h = sum_{b=0..3} ||q_{h,b}||_2 * r_band[b] + gamma_128 * ||q_h||_2 * ||k_hat||_2
        static double accumulate_head_error_bound(
            const std::array<float, kHeadDim>& q_h,
            const ResidualVec& r_band,
            float k_hat_norm) noexcept {
            if (!std::isfinite(k_hat_norm) || k_hat_norm < 0.0f) {
                return std::numeric_limits<double>::infinity();
            }
            double q_sq_total = 0.0;
            double band_term = 0.0;
            for (size_t b = 0; b < kNumBands; ++b) {
                if (!std::isfinite(r_band[b]) || r_band[b] < 0.0f) {
                    return std::numeric_limits<double>::infinity();
                }
                double q_sq_b = 0.0;
                for (size_t d = kBandBounds[b]; d < kBandBounds[b + 1]; ++d) {
                    const double qd = static_cast<double>(q_h[d]);
                    if (!std::isfinite(qd)) {
                        return std::numeric_limits<double>::infinity();
                    }
                    q_sq_b += qd * qd;
                }
                q_sq_total += q_sq_b;
                band_term += std::sqrt(q_sq_b) * static_cast<double>(r_band[b]);
            }
            const double q_norm = std::sqrt(q_sq_total);
            const double delta_h = band_term + kGamma128 * q_norm * static_cast<double>(k_hat_norm);
            return std::isfinite(delta_h) ? delta_h : std::numeric_limits<double>::infinity();
        }

        // 4-band signed-w_h certified upper bound (0 FN).
        static double compute_certified_upper_bound(
            const QueryVec& q,
            const WeightVec& w,
            const ScoreVec& d_hat,
            const ResidualVec& r_ceil,
            float k_hat_norm) noexcept {
            double s_ub = 0.0;
            for (size_t h = 0; h < kNumHeads; ++h) {
                const double wh = static_cast<double>(w[h]);
                const double dh = static_cast<double>(d_hat[h]);
                if (!std::isfinite(wh) || !std::isfinite(dh)) {
                    return std::numeric_limits<double>::infinity();
                }
                const double delta_h = accumulate_head_error_bound(q[h], r_ceil, k_hat_norm);
                if (!std::isfinite(delta_h)) {
                    return std::numeric_limits<double>::infinity();
                }
                if (wh >= 0.0) {
                    s_ub += wh * std::max(0.0, dh + delta_h);
                } else {
                    s_ub += wh * std::max(0.0, dh - delta_h);
                }
            }
            if (std::isfinite(s_ub)) {
                s_ub = std::nextafter(s_ub, std::numeric_limits<double>::infinity());
            }
            return s_ub;
        }
    };

    using Band4ResidualVec = SpectralBand4Layout::ResidualVec;

    // Max within-band condition number max_b (max_{d in b} s_d / min_{d in b} s_d)
    // for any valid partition bounds covering [0, kHeadDim). Fail-closed (+inf) on invalid input.
    template <size_t B>
    static double max_band_condition_number(const std::array<double, kHeadDim>& singular_values,
                                            const std::array<size_t, B + 1>& bounds) noexcept {
        if constexpr (B == 0) {
            return std::numeric_limits<double>::infinity();
        }
        if (bounds[0] != 0 || bounds[B] != kHeadDim) {
            return std::numeric_limits<double>::infinity();
        }
        double max_kappa = 0.0;
        for (size_t b = 0; b < B; ++b) {
            if (bounds[b + 1] <= bounds[b]) {
                return std::numeric_limits<double>::infinity();
            }
            double s_max = 0.0;
            double s_min = std::numeric_limits<double>::infinity();
            for (size_t d = bounds[b]; d < bounds[b + 1]; ++d) {
                const double v = singular_values[d];
                if (!std::isfinite(v) || v <= 0.0) {
                    return std::numeric_limits<double>::infinity();
                }
                s_max = std::max(s_max, v);
                s_min = std::min(s_min, v);
            }
            max_kappa = std::max(max_kappa, s_max / s_min);
        }
        return max_kappa;
    }

    template <size_t B>
    static double max_band_condition_number(const std::array<float, kHeadDim>& singular_values,
                                            const std::array<size_t, B + 1>& bounds) noexcept {
        std::array<double, kHeadDim> sv_d{};
        for (size_t d = 0; d < kHeadDim; ++d) {
            sv_d[d] = static_cast<double>(singular_values[d]);
        }
        return max_band_condition_number<B>(sv_d, bounds);
    }

    static double max_band_condition_number_b3(
        const std::array<double, kHeadDim>& singular_values) noexcept {
        return max_band_condition_number<kNumBands>(singular_values, kBandBounds);
    }

    static double max_band_condition_number_b3_63b(
        const std::array<double, kHeadDim>& singular_values) noexcept {
        return max_band_condition_number<SpectralBand3Layout::kNumBands>(
            singular_values, SpectralBand3Layout::kBandBounds);
    }

    static double max_band_condition_number_b4(
        const std::array<double, kHeadDim>& singular_values) noexcept {
        return max_band_condition_number<SpectralBand4Layout::kNumBands>(
            singular_values, SpectralBand4Layout::kBandBounds);
    }

    // ------------------------------------------------------------------------
    // Paket #7 Upgrade B: Feasible-Pruned 16-Pattern Joint Signed-ReLU Bound
    // ------------------------------------------------------------------------
    // Naive per-head signed-ReLU Cauchy-Schwarz upper bound with upward FP64 guard.
    static double signed_relu_naive_upper_bound(const float d[kNumHeads],
                                                const float q_norm[kNumHeads],
                                                const float w[kNumHeads],
                                                float r_bound,
                                                float k_hat_norm = 0.0f) noexcept {
        if (!d || !q_norm || !w || !std::isfinite(r_bound) || r_bound < 0.0f ||
            !std::isfinite(k_hat_norm) || k_hat_norm < 0.0f) {
            return std::numeric_limits<double>::infinity();
        }
        constexpr double kF64ErrGuard = 1.0 + 1e-13;
        const double r = static_cast<double>(r_bound);
        const double khat_n = static_cast<double>(k_hat_norm);

        double s_ub = 0.0;
        for (size_t h = 0; h < kNumHeads; ++h) {
            const double dh = static_cast<double>(d[h]);
            const double qn = static_cast<double>(q_norm[h]);
            const double wh = static_cast<double>(w[h]);
            if (!std::isfinite(dh) || !std::isfinite(qn) || qn < 0.0 || !std::isfinite(wh)) {
                return std::numeric_limits<double>::infinity();
            }
            const double delta_h = (r * qn + kGamma128 * qn * khat_n) * kF64ErrGuard;
            if (wh >= 0.0) {
                s_ub += wh * std::max(0.0, dh + delta_h);
            } else {
                s_ub += wh * std::max(0.0, dh - delta_h);
            }
        }
        if (std::isfinite(s_ub)) {
            s_ub = std::nextafter(s_ub, std::numeric_limits<double>::infinity());
        }
        return s_ub;
    }

    // Feasible Band Max-Min Joint Signed-ReLU Bound (R12-1 Opus 5.6 Paket #7 GO #1):
    //   Partition heads into H+ = {h : w_h > 0} and H- = {h : w_h < 0}.
    //   For any residual r in the feasible ball (per-band ||r_b||_2 <= r_band[b]):
    //     - For h in H+: w_h * ReLU(x_h) = w_h * x_h iff x_h > 0, so we maximize
    //       over P in Feas(H+) (pre-pruning dead/always-active heads in H+).
    //     - For h in H-: w_h * ReLU(x_h) = min(0, w_h * x_h), so BOTH 0 and w_h * x_h
    //       are valid upper bounds for ALL x_h. Thus EVERY subset N subseteq H- is
    //       0-FN valid, and taking min_{N subseteq H-} UB_band(P U N) is strictly 0-FN
    //       and <= max_{N in Feas(H-)} UB_band(P U N) on 100% of inputs!
    //   Total evaluations: |Feas(H+)| * 2^|H-| <= 2^|H+| * 2^|H-| <= 2^4 = 16.
    template <size_t B>
    static double signed_relu_joint_band_upper_bound_feasible(
        const float d[kNumHeads],
        const float q_norm[kNumHeads],
        const float w[kNumHeads],
        const std::array<float, B>& r_band,
        const std::array<size_t, B + 1>& bounds,
        const float q_vecs[kNumHeads][kHeadDim],
        float k_hat_norm = 0.0f,
        int* out_eval_count = nullptr) noexcept {
        if (out_eval_count) {
            *out_eval_count = 0;
        }
        if constexpr (B == 0) {
            return std::numeric_limits<double>::infinity();
        }
        if (!d || !q_norm || !w || !q_vecs ||
            !std::isfinite(k_hat_norm) || k_hat_norm < 0.0f ||
            bounds[0] != 0 || bounds[B] != kHeadDim) {
            return std::numeric_limits<double>::infinity();
        }
        for (size_t b = 0; b < B; ++b) {
            if (bounds[b + 1] <= bounds[b] || !std::isfinite(r_band[b]) || r_band[b] < 0.0f) {
                return std::numeric_limits<double>::infinity();
            }
        }

        constexpr double kF64ErrGuard = 1.0 + 1e-13;
        const double khat_n = static_cast<double>(k_hat_norm);

        std::array<double, kNumHeads> eps_h{};
        std::array<double, kNumHeads> delta_h{};
        uint32_t forced_pos_mask = 0u;
        std::array<uint32_t, kNumHeads> ambig_pos_heads{};
        size_t num_ambig_pos = 0;
        std::array<uint32_t, kNumHeads> neg_heads{};
        size_t num_neg = 0;

        for (size_t h = 0; h < kNumHeads; ++h) {
            const double dh = static_cast<double>(d[h]);
            const double qn_in = static_cast<double>(q_norm[h]);
            const double wh = static_cast<double>(w[h]);
            if (!std::isfinite(dh) || !std::isfinite(qn_in) || qn_in < 0.0 || !std::isfinite(wh)) {
                return std::numeric_limits<double>::infinity();
            }
            double q_sq_total = 0.0;
            double band_err = 0.0;
            for (size_t b = 0; b < B; ++b) {
                double q_sq_b = 0.0;
                for (size_t i = bounds[b]; i < bounds[b + 1]; ++i) {
                    const double qi = static_cast<double>(q_vecs[h][i]);
                    if (!std::isfinite(qi)) {
                        return std::numeric_limits<double>::infinity();
                    }
                    q_sq_b += qi * qi;
                }
                q_sq_total += q_sq_b;
                band_err += std::sqrt(q_sq_b) * static_cast<double>(r_band[b]);
            }
            const double qn_vec = std::sqrt(q_sq_total);
            const double qn_eff = std::max(qn_in, qn_vec);
            eps_h[h] = kGamma128 * qn_eff * khat_n;
            // Account for caller q_norm inflation if qn_in > qn_vec.
            const double r_extra = (qn_in > qn_vec)
                ? (qn_in - qn_vec) * static_cast<double>(*std::max_element(r_band.begin(), r_band.end()))
                : 0.0;
            delta_h[h] = (band_err + r_extra + eps_h[h]) * kF64ErrGuard;

            if (wh > 0.0) {
                if (dh + delta_h[h] <= 0.0) {
                    // Dead positive head: s_h MUST be 0.
                } else if (dh - delta_h[h] >= 0.0) {
                    // Always-active positive head: s_h MUST be 1.
                    forced_pos_mask |= (1u << h);
                } else {
                    // Ambiguous positive head: branch over {0, 1}.
                    ambig_pos_heads[num_ambig_pos++] = static_cast<uint32_t>(h);
                }
            } else if (wh < 0.0) {
                // Negative head: every subset N subseteq H- gives a valid 0-FN UB!
                neg_heads[num_neg++] = static_cast<uint32_t>(h);
            }
        }

        // Compute per-head band upper bound reference matching SpectralBand*Layout::compute_certified_upper_bound
        // (no extra 1e-13 inflation factor or caller-q_norm slack) so output is 100% <= it and 0-FN.
        double per_head_band_ub = 0.0;
        for (size_t h = 0; h < kNumHeads; ++h) {
            const double dh = static_cast<double>(d[h]);
            const double wh = static_cast<double>(w[h]);
            double q_sq_total = 0.0;
            double band_err = 0.0;
            for (size_t b = 0; b < B; ++b) {
                double q_sq_b = 0.0;
                for (size_t i = bounds[b]; i < bounds[b + 1]; ++i) {
                    const double qi = static_cast<double>(q_vecs[h][i]);
                    q_sq_b += qi * qi;
                }
                q_sq_total += q_sq_b;
                band_err += std::sqrt(q_sq_b) * static_cast<double>(r_band[b]);
            }
            const double d_ph = band_err + kGamma128 * std::sqrt(q_sq_total) * khat_n;
            if (wh >= 0.0) {
                per_head_band_ub += wh * std::max(0.0, dh + d_ph);
            } else {
                per_head_band_ub += wh * std::max(0.0, dh - d_ph);
            }
        }
        if (std::isfinite(per_head_band_ub)) {
            per_head_band_ub = std::nextafter(per_head_band_ub, std::numeric_limits<double>::infinity());
        }

        const uint32_t num_feas_pos = 1u << num_ambig_pos;
        const uint32_t num_neg_subsets = 1u << num_neg;
        if (out_eval_count) {
            *out_eval_count = static_cast<int>(num_feas_pos * num_neg_subsets);
        }

        // Feasible Band Max-Min: max_{P in Feas(H+)} min_{N subseteq H-} UB_band(P U N)
        double max_over_p = -std::numeric_limits<double>::infinity();
        for (uint32_t p_combo = 0; p_combo < num_feas_pos; ++p_combo) {
            uint32_t p_mask = forced_pos_mask;
            for (size_t i = 0; i < num_ambig_pos; ++i) {
                if ((p_combo >> i) & 1u) {
                    p_mask |= (1u << ambig_pos_heads[i]);
                }
            }

            double min_over_n = std::numeric_limits<double>::infinity();
            for (uint32_t n_combo = 0; n_combo < num_neg_subsets; ++n_combo) {
                uint32_t mask = p_mask;
                for (size_t i = 0; i < num_neg; ++i) {
                    if ((n_combo >> i) & 1u) {
                        mask |= (1u << neg_heads[i]);
                    }
                }

                double linear_term = 0.0;
                double sum_abs_lin = 0.0;
                double eps_term = 0.0;
                std::array<double, kHeadDim> wq_sum{};
                for (size_t h = 0; h < kNumHeads; ++h) {
                    if (!((mask >> h) & 1u)) {
                        continue;
                    }
                    const double wh = static_cast<double>(w[h]);
                    const double dh = static_cast<double>(d[h]);
                    const double term = wh * dh;
                    linear_term += term;
                    sum_abs_lin += std::abs(term);
                    eps_term += std::abs(wh) * eps_h[h];
                    for (size_t i = 0; i < kHeadDim; ++i) {
                        wq_sum[i] += wh * static_cast<double>(q_vecs[h][i]);
                    }
                }

                double band_wq_term = 0.0;
                for (size_t b = 0; b < B; ++b) {
                    double wq_sq_b = 0.0;
                    for (size_t i = bounds[b]; i < bounds[b + 1]; ++i) {
                        wq_sq_b += wq_sum[i] * wq_sum[i];
                    }
                    band_wq_term += static_cast<double>(r_band[b]) * std::sqrt(wq_sq_b);
                }

                const double err_term = (band_wq_term + eps_term) * kF64ErrGuard;
                const double abs_lin_guard = sum_abs_lin * 1e-14;
                const double ub_pn = linear_term + err_term + abs_lin_guard;
                if (!std::isfinite(ub_pn)) {
                    return std::numeric_limits<double>::infinity();
                }
                if (ub_pn < min_over_n) {
                    min_over_n = ub_pn;
                }
            }

            if (min_over_n > max_over_p) {
                max_over_p = min_over_n;
            }
        }

        if (std::isfinite(max_over_p)) {
            max_over_p = std::nextafter(max_over_p, std::numeric_limits<double>::infinity());
        }
        return std::min(max_over_p, per_head_band_ub);
    }

    // Feasible Max-Min joint signed-ReLU upper bound (R12-1 Opus 5.6 Paket #7 GO #1):
    //   1. Partition heads into H+ = {h : w_h > 0} and H- = {h : w_h < 0}.
    //   2. Pre-prune infeasible sign patterns on H+:
    //        if d_h + delta_h <= 0 -> s_h MUST be 0 (dead head)
    //        if d_h - delta_h >= 0 -> s_h MUST be 1 (always-active head)
    //        else                  -> s_h branches over {0, 1}
    //   3. For negative heads H-, w_h * ReLU(x_h) = min(0, w_h * x_h) <= 0 and <= w_h * x_h,
    //      so EVERY subset N subseteq H- yields a valid 0-FN upper bound.
    //      Evaluate: max_{P in Feas(H+)} min_{N subseteq H-} UB(P U N) (<= 16 evals).
    //   4. Return min(max_min_ub, naive_per_head_ub).
    //
    // Guarantees:
    //   - 0 False Negatives (strictly valid for every r with ||r||_2 <= r_bound)
    //   - <= legacy max-over-N feasible bound on 100% of inputs
    //   - <= signed_relu_naive_upper_bound(...) on 100% of inputs
    static double signed_relu_joint_upper_bound_feasible(
        const float d[kNumHeads],
        const float q_norm[kNumHeads],
        const float w[kNumHeads],
        float r_bound,
        const float q_vecs[kNumHeads][kHeadDim],
        float k_hat_norm = 0.0f,
        int* out_feasible_masks = nullptr) noexcept {
        if (out_feasible_masks) {
            *out_feasible_masks = 0;
        }
        if (!d || !q_norm || !w || !q_vecs ||
            !std::isfinite(r_bound) || r_bound < 0.0f ||
            !std::isfinite(k_hat_norm) || k_hat_norm < 0.0f) {
            return std::numeric_limits<double>::infinity();
        }

        constexpr double kF64ErrGuard = 1.0 + 1e-13;
        const double r = static_cast<double>(r_bound);
        const double khat_n = static_cast<double>(k_hat_norm);

        std::array<double, kNumHeads> qn_eff{};
        std::array<double, kNumHeads> qn_caller{};
        std::array<double, kNumHeads> eps_h{};
        std::array<double, kNumHeads> delta_h{};
        uint32_t forced_pos_mask = 0u;
        std::array<uint32_t, kNumHeads> ambig_pos_heads{};
        size_t num_ambig_pos = 0;
        std::array<uint32_t, kNumHeads> neg_heads{};
        size_t num_neg = 0;

        for (size_t h = 0; h < kNumHeads; ++h) {
            const double dh = static_cast<double>(d[h]);
            const double qn_in = static_cast<double>(q_norm[h]);
            const double wh = static_cast<double>(w[h]);
            if (!std::isfinite(dh) || !std::isfinite(qn_in) || qn_in < 0.0 || !std::isfinite(wh)) {
                return std::numeric_limits<double>::infinity();
            }
            double q_sq = 0.0;
            for (size_t i = 0; i < kHeadDim; ++i) {
                const double qi = static_cast<double>(q_vecs[h][i]);
                if (!std::isfinite(qi)) {
                    return std::numeric_limits<double>::infinity();
                }
                q_sq += qi * qi;
            }
            const double qn_vec = std::sqrt(q_sq);
            qn_caller[h] = qn_in;
            qn_eff[h] = std::max(qn_in, qn_vec);
            eps_h[h] = kGamma128 * qn_eff[h] * khat_n;
            delta_h[h] = (r * qn_eff[h] + eps_h[h]) * kF64ErrGuard;

            if (wh > 0.0) {
                if (dh + delta_h[h] <= 0.0) {
                    // Dead positive head: s_h MUST be 0.
                } else if (dh - delta_h[h] >= 0.0) {
                    // Always-active positive head: s_h MUST be 1.
                    forced_pos_mask |= (1u << h);
                } else {
                    // Ambiguous positive head: branch over {0, 1}.
                    ambig_pos_heads[num_ambig_pos++] = static_cast<uint32_t>(h);
                }
            } else if (wh < 0.0) {
                // Negative head: every subset N subseteq H- is valid for 0-FN min.
                neg_heads[num_neg++] = static_cast<uint32_t>(h);
            }
        }

        // Compute naive per-head upper bound (using caller q_norm for strict <= parity).
        double naive_ub = 0.0;
        for (size_t h = 0; h < kNumHeads; ++h) {
            const double dh = static_cast<double>(d[h]);
            const double wh = static_cast<double>(w[h]);
            const double d_naive = (r * qn_caller[h] + kGamma128 * qn_caller[h] * khat_n) * kF64ErrGuard;
            if (wh >= 0.0) {
                naive_ub += wh * std::max(0.0, dh + d_naive);
            } else {
                naive_ub += wh * std::max(0.0, dh - d_naive);
            }
        }
        if (std::isfinite(naive_ub)) {
            naive_ub = std::nextafter(naive_ub, std::numeric_limits<double>::infinity());
        }

        const uint32_t num_feas_pos = 1u << num_ambig_pos;
        const uint32_t num_neg_subsets = 1u << num_neg;
        if (out_feasible_masks) {
            *out_feasible_masks = static_cast<int>(num_feas_pos * num_neg_subsets);
        }

        // Feasible Max-Min: max_{P in Feas(H+)} min_{N subseteq H-} UB(P U N)
        double max_over_p = -std::numeric_limits<double>::infinity();
        for (uint32_t p_combo = 0; p_combo < num_feas_pos; ++p_combo) {
            uint32_t p_mask = forced_pos_mask;
            for (size_t b = 0; b < num_ambig_pos; ++b) {
                if ((p_combo >> b) & 1u) {
                    p_mask |= (1u << ambig_pos_heads[b]);
                }
            }

            double min_over_n = std::numeric_limits<double>::infinity();
            for (uint32_t n_combo = 0; n_combo < num_neg_subsets; ++n_combo) {
                uint32_t mask = p_mask;
                for (size_t b = 0; b < num_neg; ++b) {
                    if ((n_combo >> b) & 1u) {
                        mask |= (1u << neg_heads[b]);
                    }
                }

                double linear_term = 0.0;
                double sum_abs_lin = 0.0;
                double eps_term = 0.0;
                std::array<double, kHeadDim> wq_sum{};
                for (size_t h = 0; h < kNumHeads; ++h) {
                    if (!((mask >> h) & 1u)) {
                        continue;
                    }
                    const double wh = static_cast<double>(w[h]);
                    const double dh = static_cast<double>(d[h]);
                    const double term = wh * dh;
                    linear_term += term;
                    sum_abs_lin += std::abs(term);
                    eps_term += std::abs(wh) * eps_h[h];
                    for (size_t i = 0; i < kHeadDim; ++i) {
                        wq_sum[i] += wh * static_cast<double>(q_vecs[h][i]);
                    }
                }

                double wq_sq = 0.0;
                for (size_t i = 0; i < kHeadDim; ++i) {
                    wq_sq += wq_sum[i] * wq_sum[i];
                }
                const double wq_norm = std::sqrt(wq_sq);
                const double err_term = (r * wq_norm + eps_term) * kF64ErrGuard;
                const double abs_lin_guard = sum_abs_lin * 1e-14;
                const double ub_pn = linear_term + err_term + abs_lin_guard;
                if (!std::isfinite(ub_pn)) {
                    return std::numeric_limits<double>::infinity();
                }
                if (ub_pn < min_over_n) {
                    min_over_n = ub_pn;
                }
            }

            if (min_over_n > max_over_p) {
                max_over_p = min_over_n;
            }
        }

        if (std::isfinite(max_over_p)) {
            max_over_p = std::nextafter(max_over_p, std::numeric_limits<double>::infinity());
        }
        return std::min(max_over_p, naive_ub);
    }
};

static_assert(SplitOrvqCertPruner::SpectralBand3Layout::is_valid(),
              "SpectralBand3Layout must partition 128 dims with exact 63-bit codebook budget");
static_assert(SplitOrvqCertPruner::SpectralBand4Layout::is_valid(),
              "SpectralBand4Layout must partition 128 dims");

// ============================================================================
// Component D: CausalContentBucketScreener (Paket #7 P6)
// ============================================================================
// Sub-quadratic causal content-clustered bucket index (M_c = ceil(sqrt(L))).
// Guarantees:
//   - STRICT ZERO future leakage: queries at t_q only touch keys with t <= t_q
//     and bucket radii r_b(<= t_q) computed strictly from the causal prefix
//     (and centroids formed at t <= t_q under online causal seeding).
//   - EXACT 0 False Negatives vs brute-force causal Top-K across mixed-sign w_h
//     via SplitOrvqCertPruner::signed_relu_joint_upper_bound_feasible.
class CausalContentBucketScreener {
public:
    static constexpr size_t kNumHeads = SplitOrvqCertPruner::kNumHeads;
    static constexpr size_t kHeadDim = SplitOrvqCertPruner::kHeadDim;

    using KeyVec = std::array<float, kHeadDim>;
    using QueryVec = SplitOrvqCertPruner::QueryVec;
    using WeightVec = SplitOrvqCertPruner::WeightVec;

    struct ScoredToken {
        uint32_t token_id = 0;
        double score = 0.0;
    };

    struct QueryStats {
        size_t buckets_total = 0;
        size_t buckets_active = 0;    // buckets containing >= 1 key with t <= t_q
        size_t buckets_visited = 0;   // active buckets scanned member-by-member
        size_t buckets_skipped = 0;   // active buckets certified-pruned
        size_t keys_causal_total = 0; // total keys with t <= t_q
        size_t keys_scanned = 0;      // causal keys scored exactly

        double bucket_skip_ratio() const noexcept {
            return (buckets_active == 0)
                       ? 0.0
                       : static_cast<double>(buckets_skipped) /
                             static_cast<double>(buckets_active);
        }

        double key_skip_ratio() const noexcept {
            return (keys_causal_total == 0)
                       ? 0.0
                       : 1.0 - (static_cast<double>(keys_scanned) /
                                static_cast<double>(keys_causal_total));
        }
    };

    static constexpr size_t recommended_bucket_count(size_t seq_len) noexcept {
        if (seq_len == 0) return 1;
        size_t r = 1;
        while (r < (seq_len / r)) {
            ++r;
        }
        return (r * r < seq_len) ? (r + 1) : r;
    }

    explicit CausalContentBucketScreener(size_t num_buckets = 64)
        : max_buckets_(std::max<size_t>(1, num_buckets)) {
        buckets_.reserve(max_buckets_);
    }

    void clear() {
        buckets_.clear();
        total_keys_ = 0;
        fixed_centroids_ = false;
    }

    // Optional explicit centroid initialization (must be called before insert).
    // Centroids remain immutable across inserts so prefix_max_radius is exact and causal.
    void init_centroids(const std::vector<KeyVec>& centroids) {
        clear();
        if (centroids.empty()) {
            return;
        }
        max_buckets_ = centroids.size();
        buckets_.reserve(max_buckets_);
        for (const auto& c : centroids) {
            Bucket b{};
            b.centroid = c;
            b.centroid_norm = compute_norm_ceil_f32(c);
            b.centroid_t = 0;
            b.has_centroid_t = false;
            buckets_.push_back(std::move(b));
        }
        fixed_centroids_ = true;
    }

    // Insert (token_id, key). Maintains strictly ascending token_id order per bucket
    // and exact upward-rounded prefix_max_radius so r_b(<= t_q) is retrieved in O(1).
    void insert(uint32_t token_id, const KeyVec& key) {
        size_t b_idx = 0;
        if (!fixed_centroids_ && buckets_.size() < max_buckets_) {
            bool exact_dup = false;
            for (size_t i = 0; i < buckets_.size(); ++i) {
                if (squared_dist_f64(key, buckets_[i].centroid) == 0.0) {
                    b_idx = i;
                    exact_dup = true;
                    break;
                }
            }
            if (!exact_dup) {
                Bucket b{};
                b.centroid = key;
                b.centroid_norm = compute_norm_ceil_f32(key);
                b.centroid_t = token_id;
                b.has_centroid_t = true;
                b_idx = buckets_.size();
                buckets_.push_back(std::move(b));
            }
        } else {
            double best_d2 = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < buckets_.size(); ++i) {
                const double d2 = squared_dist_f64(key, buckets_[i].centroid);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    b_idx = i;
                }
            }
        }

        Bucket& b = buckets_[b_idx];
        const float dist_ceil = dist_ceil_f32(key, b.centroid);

        if (b.token_ids.empty() || token_id >= b.token_ids.back()) {
            const float prev_r = b.prefix_max_radius.empty() ? 0.0f : b.prefix_max_radius.back();
            b.token_ids.push_back(token_id);
            b.keys.push_back(key);
            b.prefix_max_radius.push_back(std::max(prev_r, dist_ceil));
            if (b.token_ids.size() == 1) {
                b.min_t = token_id;
            }
        } else {
            // Out-of-order insertion fallback: keep bucket sorted by token_id.
            auto it = std::upper_bound(b.token_ids.begin(), b.token_ids.end(), token_id);
            const size_t pos = static_cast<size_t>(it - b.token_ids.begin());
            b.token_ids.insert(it, token_id);
            b.keys.insert(b.keys.begin() + static_cast<std::ptrdiff_t>(pos), key);
            b.prefix_max_radius.insert(
                b.prefix_max_radius.begin() + static_cast<std::ptrdiff_t>(pos), 0.0f);
            float running = (pos == 0) ? 0.0f : b.prefix_max_radius[pos - 1];
            for (size_t i = pos; i < b.token_ids.size(); ++i) {
                const float d_i = dist_ceil_f32(b.keys[i], b.centroid);
                running = std::max(running, d_i);
                b.prefix_max_radius[i] = running;
            }
            b.min_t = b.token_ids.front();
        }
        ++total_keys_;
    }

    // Certify a single bucket strictly over its causal prefix t <= t_q.
    // Returns true ONLY when the entire causal prefix of bucket_idx has UB < tau_k.
    bool is_causal_bucket_certified(size_t bucket_idx,
                                    uint32_t t_q,
                                    const QueryVec& q_vecs,
                                    const WeightVec& w,
                                    double tau_k,
                                    double* out_ub = nullptr) const noexcept {
        if (bucket_idx >= buckets_.size()) {
            return true;
        }
        const Bucket& b = buckets_[bucket_idx];
        const size_t causal_count = causal_prefix_len(b, t_q);
        if (causal_count == 0) {
            if (out_ub) *out_ub = -std::numeric_limits<double>::infinity();
            return true;
        }
        float q_norm[kNumHeads]{};
        float q_raw[kNumHeads][kHeadDim]{};
        float w_raw[kNumHeads]{};
        for (size_t h = 0; h < kNumHeads; ++h) {
            q_norm[h] = compute_norm_ceil_f32(q_vecs[h]);
            w_raw[h] = w[h];
            for (size_t d = 0; d < kHeadDim; ++d) {
                q_raw[h][d] = q_vecs[h][d];
            }
        }
        const float r_causal = b.prefix_max_radius[causal_count - 1];
        const double ub = compute_bucket_ub(b, r_causal, q_raw, q_norm, w_raw);
        if (out_ub) *out_ub = ub;
        return SplitOrvqCertPruner::can_safely_prune(ub, tau_k);
    }

    // Exact causal Top-K query at position t_q with 0 future leakage and 0 FN.
    void query_topk(uint32_t t_q,
                    size_t top_k,
                    const QueryVec& q_vecs,
                    const WeightVec& w,
                    std::vector<ScoredToken>& out_topk,
                    QueryStats* out_stats = nullptr) const {
        out_topk.clear();
        QueryStats stats{};
        stats.buckets_total = buckets_.size();

        if (top_k == 0 || buckets_.empty()) {
            if (out_stats) *out_stats = stats;
            return;
        }

        float q_norm[kNumHeads]{};
        float q_raw[kNumHeads][kHeadDim]{};
        float w_raw[kNumHeads]{};
        for (size_t h = 0; h < kNumHeads; ++h) {
            q_norm[h] = compute_norm_ceil_f32(q_vecs[h]);
            w_raw[h] = w[h];
            for (size_t d = 0; d < kHeadDim; ++d) {
                q_raw[h][d] = q_vecs[h][d];
            }
        }

        struct ActiveBucket {
            size_t bucket_idx = 0;
            size_t causal_count = 0;
            double ub = 0.0;
        };
        std::vector<ActiveBucket> active;
        active.reserve(buckets_.size());

        for (size_t i = 0; i < buckets_.size(); ++i) {
            const Bucket& b = buckets_[i];
            const size_t cnt = causal_prefix_len(b, t_q);
            if (cnt == 0) {
                continue;
            }
            const float r_causal = b.prefix_max_radius[cnt - 1];
            const double ub = compute_bucket_ub(b, r_causal, q_raw, q_norm, w_raw);
            active.push_back(ActiveBucket{i, cnt, ub});
            stats.keys_causal_total += cnt;
        }
        stats.buckets_active = active.size();

        // Visit highest-UB buckets first so tau_k rises rapidly for certified pruning.
        std::sort(active.begin(), active.end(),
                  [](const ActiveBucket& a, const ActiveBucket& b) {
                      return a.ub > b.ub;
                  });

        // Min-heap comparator: top() holds the worst (smallest score, largest token_id) in Top-K.
        auto worst_first = [](const ScoredToken& a, const ScoredToken& b) {
            if (a.score != b.score) {
                return a.score > b.score;
            }
            return a.token_id < b.token_id;
        };

        std::vector<ScoredToken> heap;
        heap.reserve(top_k + 1);

        for (size_t a_idx = 0; a_idx < active.size(); ++a_idx) {
            const ActiveBucket& ab = active[a_idx];
            if (heap.size() == top_k &&
                SplitOrvqCertPruner::can_safely_prune(ab.ub, heap.front().score)) {
                stats.buckets_skipped += (active.size() - a_idx);
                break;
            }

            ++stats.buckets_visited;
            const Bucket& b = buckets_[ab.bucket_idx];
            for (size_t j = 0; j < ab.causal_count; ++j) {
                const uint32_t tok = b.token_ids[j];
                const double s = exact_relu_score(q_vecs, w, b.keys[j]);
                ++stats.keys_scanned;

                if (heap.size() < top_k) {
                    heap.push_back(ScoredToken{tok, s});
                    std::push_heap(heap.begin(), heap.end(), worst_first);
                } else if (s > heap.front().score ||
                           (s == heap.front().score && tok < heap.front().token_id)) {
                    std::pop_heap(heap.begin(), heap.end(), worst_first);
                    heap.back() = ScoredToken{tok, s};
                    std::push_heap(heap.begin(), heap.end(), worst_first);
                }
            }
        }

        // Return sorted descending by score (ascending token_id on ties).
        std::sort(heap.begin(), heap.end(),
                  [](const ScoredToken& a, const ScoredToken& b) {
                      if (a.score != b.score) {
                          return a.score > b.score;
                      }
                      return a.token_id < b.token_id;
                  });
        out_topk = std::move(heap);
        if (out_stats) {
            *out_stats = stats;
        }
    }

    static double exact_relu_score(const QueryVec& q_vecs,
                                   const WeightVec& w,
                                   const KeyVec& key) noexcept {
        double total = 0.0;
        for (size_t h = 0; h < kNumHeads; ++h) {
            double dot = 0.0;
            for (size_t d = 0; d < kHeadDim; ++d) {
                dot += static_cast<double>(q_vecs[h][d]) * static_cast<double>(key[d]);
            }
            if (dot > 0.0) {
                total += static_cast<double>(w[h]) * dot;
            }
        }
        return total;
    }

    size_t num_buckets() const noexcept { return buckets_.size(); }
    size_t max_buckets() const noexcept { return max_buckets_; }
    size_t num_keys() const noexcept { return total_keys_; }

private:
    struct Bucket {
        KeyVec centroid{};
        float centroid_norm = 0.0f;
        uint32_t centroid_t = 0;
        uint32_t min_t = 0;
        bool has_centroid_t = false;
        std::vector<uint32_t> token_ids;
        std::vector<KeyVec> keys;
        std::vector<float> prefix_max_radius; // non-decreasing, strictly upward-rounded
    };

    static size_t causal_prefix_len(const Bucket& b, uint32_t t_q) noexcept {
        if (b.token_ids.empty() || b.min_t > t_q) {
            return 0;
        }
        if (b.token_ids.back() <= t_q) {
            return b.token_ids.size();
        }
        auto it = std::upper_bound(b.token_ids.begin(), b.token_ids.end(), t_q);
        return static_cast<size_t>(it - b.token_ids.begin());
    }

    static double squared_dist_f64(const KeyVec& a, const KeyVec& b) noexcept {
        double s = 0.0;
        for (size_t d = 0; d < kHeadDim; ++d) {
            const double diff = static_cast<double>(a[d]) - static_cast<double>(b[d]);
            s += diff * diff;
        }
        return s;
    }

    static float compute_norm_ceil_f32(const KeyVec& v) noexcept {
        double sq = 0.0;
        for (size_t d = 0; d < kHeadDim; ++d) {
            const double x = static_cast<double>(v[d]);
            if (!std::isfinite(x)) {
                return std::numeric_limits<float>::infinity();
            }
            sq += x * x;
        }
        if (!std::isfinite(sq)) {
            return std::numeric_limits<float>::infinity();
        }
        const double exact = std::sqrt(sq);
        float out = static_cast<float>(exact);
        if (static_cast<double>(out) < exact) {
            out = std::nextafter(out, std::numeric_limits<float>::infinity());
        }
        return out;
    }

    static float dist_ceil_f32(const KeyVec& a, const KeyVec& b) noexcept {
        const double d2 = squared_dist_f64(a, b);
        if (!std::isfinite(d2)) {
            return std::numeric_limits<float>::infinity();
        }
        const double exact = std::sqrt(d2) * (1.0 + 1e-13);
        float out = static_cast<float>(exact);
        if (static_cast<double>(out) < exact) {
            out = std::nextafter(out, std::numeric_limits<float>::infinity());
        }
        return std::isfinite(out) ? out : std::numeric_limits<float>::infinity();
    }

    static double compute_bucket_ub(const Bucket& b,
                                    float r_causal,
                                    const float q_raw[kNumHeads][kHeadDim],
                                    const float q_norm[kNumHeads],
                                    const float w_raw[kNumHeads]) noexcept {
        float d_c[kNumHeads]{};
        for (size_t h = 0; h < kNumHeads; ++h) {
            double dot = 0.0;
            for (size_t d = 0; d < kHeadDim; ++d) {
                dot += static_cast<double>(q_raw[h][d]) * static_cast<double>(b.centroid[d]);
            }
            d_c[h] = static_cast<float>(dot);
        }
        return SplitOrvqCertPruner::signed_relu_joint_upper_bound_feasible(
            d_c, q_norm, w_raw, r_causal, q_raw, b.centroid_norm);
    }

    size_t max_buckets_ = 64;
    size_t total_keys_ = 0;
    bool fixed_centroids_ = false;
    std::vector<Bucket> buckets_;
};

// ============================================================================
// Component E (R12-1 Opus 5.6): Beta-Binomial Mixture E-Value Gate
// ============================================================================
// Anytime-valid sequential e-process for H0: p = p0 (default 0.5) under a
// symmetric Beta(alpha, alpha) mixture prior:
//   E(s, f; a, p0) = [B(a + s, a + f) / B(a, a)] / [p0^s * (1 - p0)^f]
//
// - Legacy default alpha = 0.5 (Jeffreys prior): 6:0 -> E = 14.4375 < 20.
// - R12-1 early-stop alpha = 0.2:               6:0 -> E = 21.7516 >= 20!
class BetaBinomialEValue {
public:
    static constexpr double kDefaultAlpha = 0.5;     // Legacy Jeffreys prior (backward-compatible)
    static constexpr double kEarlyStopAlpha = 0.2;   // R12-1 Opus 5.6 prior: 6:0 early stop (E = 21.75 >= 20)
    static constexpr double kDefaultThreshold = 20.0; // Ville alpha = 1/20 = 0.05
    static constexpr double kDefaultNullP = 0.5;

    explicit BetaBinomialEValue(double alpha = kDefaultAlpha,
                                double threshold = kDefaultThreshold,
                                double null_p = kDefaultNullP) noexcept
        : alpha_(alpha), threshold_(threshold), null_p_(null_p) {}

    void reset() noexcept {
        wins_ = 0;
        losses_ = 0;
        log_e_ = 0.0;
        stopped_ = false;
    }

    static double compute_log_e_value(size_t wins,
                                      size_t losses,
                                      double alpha = kDefaultAlpha,
                                      double null_p = kDefaultNullP) noexcept {
        if (!std::isfinite(alpha) || alpha <= 0.0 ||
            !std::isfinite(null_p) || null_p <= 0.0 || null_p >= 1.0) {
            return -std::numeric_limits<double>::infinity();
        }
        const double s = static_cast<double>(wins);
        const double f = static_cast<double>(losses);
        const double log_beta_num =
            std::lgamma(alpha + s) + std::lgamma(alpha + f) - std::lgamma(2.0 * alpha + s + f);
        const double log_beta_den =
            2.0 * std::lgamma(alpha) - std::lgamma(2.0 * alpha);
        const double log_null = s * std::log(null_p) + f * std::log(1.0 - null_p);
        return (log_beta_num - log_beta_den) - log_null;
    }

    static double compute_e_value(size_t wins,
                                  size_t losses,
                                  double alpha = kDefaultAlpha,
                                  double null_p = kDefaultNullP) noexcept {
        const double le = compute_log_e_value(wins, losses, alpha, null_p);
        if (!std::isfinite(le)) {
            return (le > 0.0) ? std::numeric_limits<double>::infinity() : 0.0;
        }
        if (le >= 709.0) {
            return std::numeric_limits<double>::infinity();
        }
        return std::exp(le);
    }

    static bool should_early_stop(size_t wins,
                                  size_t losses,
                                  double alpha = kDefaultAlpha,
                                  double threshold = kDefaultThreshold,
                                  double null_p = kDefaultNullP) noexcept {
        if (!std::isfinite(threshold) || threshold <= 0.0) {
            return false;
        }
        return compute_log_e_value(wins, losses, alpha, null_p) >= std::log(threshold);
    }

    bool observe(bool win) noexcept {
        if (win) {
            ++wins_;
        } else {
            ++losses_;
        }
        log_e_ = compute_log_e_value(wins_, losses_, alpha_, null_p_);
        if (!stopped_ && std::isfinite(threshold_) && threshold_ > 0.0 &&
            log_e_ >= std::log(threshold_)) {
            stopped_ = true;
        }
        return stopped_;
    }

    size_t wins() const noexcept { return wins_; }
    size_t losses() const noexcept { return losses_; }
    double alpha() const noexcept { return alpha_; }
    double threshold() const noexcept { return threshold_; }
    double null_p() const noexcept { return null_p_; }
    double log_e_value() const noexcept { return log_e_; }
    double e_value() const noexcept {
        if (!std::isfinite(log_e_)) {
            return (log_e_ > 0.0) ? std::numeric_limits<double>::infinity() : 0.0;
        }
        return (log_e_ >= 709.0) ? std::numeric_limits<double>::infinity() : std::exp(log_e_);
    }
    bool early_stopped() const noexcept { return stopped_; }

private:
    double alpha_ = kDefaultAlpha;
    double threshold_ = kDefaultThreshold;
    double null_p_ = kDefaultNullP;
    size_t wins_ = 0;
    size_t losses_ = 0;
    double log_e_ = 0.0;
    bool stopped_ = false;
};

} // namespace hf::nemochonk::longctx_accel
