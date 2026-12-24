#pragma once

// W7-25: Continuous Multi-Sequence (B=4/8, M=1) Batch Scheduler & Slot Table Core
//
// Directly addresses W7-19 Anomaly A (single PriorityTurnGate serialization:
// B=4 -> 1.13x, B=8 -> 1.07x) and Paket #7 P4 / Packet #14 P1 (Core-v6 Gate-6,
// gamma = 0.7325):
//   - At B=8, M=7 explodes the MoE expert union to U = 160.6 / 512.
//   - At B=8, M=1 keeps U = 44.3 / 512 and beats (B=8, M=7) decisively on
//     aggregate throughput (3.06x..7.18x vs B=1).
//   - W6-10 FP16 Commit-by-Replay GDP-H3 state budgets (strictly < 211.31 MiB
//     existing 7-slot FP32 ring):
//       (B=4, M=1):  78.49 MiB  (1 FP32 anchor + 3 FP16 shadow, 0 MiB replay)
//       (B=8, M=1): 142.89 MiB  (1 FP32 anchor + 7 FP16 shadow, 0 MiB replay)
//       (B=8, M=4): 170.09 MiB  (1 FP32 anchor + 7 FP16 shadow, 27.20 MiB replay)
//
// Pure C++20 header-only, stdlib + read-only sibling headers only.
// Zero heap allocations per decode step (fixed-capacity slot & queue tables).
// 0% GPU dependencies.

#include "nemochonk_adaptive_mtp_k.hpp"
#include "nemochonk_batch_pareto.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace hf::nemochonk::batch_sched {

// ============================================================================
// Core-v6 Architectural & Policy Constants
// ============================================================================

inline constexpr uint32_t kMaxSlots = 8;
inline constexpr uint32_t kMaxQueueDepth = 64;

inline constexpr double kLegacyGdpRing7SlotMiB = 211.31;
inline constexpr double kMoEGamma = 0.7325;         // Core-v6 Gate-6 (R^2 = 0.9966)
inline constexpr uint32_t kMoEExpertsCoreV6 = 352;  // REAP-352
inline constexpr uint32_t kMoEExpertsFull = 512;    // Full 512-expert reference
inline constexpr double kMoETopK = 10.0;            // Active experts per token

inline constexpr double kLowAlphaB2Threshold = 0.45;
inline constexpr uint32_t kDefaultFairnessAgeThreshold = 8;
inline constexpr uint32_t kDefaultMaxPreemptions = 2;
inline constexpr uint32_t kDefaultQuantumTokens = 64;  // R11-5: fairness rotation quantum (0 = disabled)

// ============================================================================
// Request Priority & Scheduling Types
// ============================================================================

enum class RequestPriority : uint8_t {
    Background = 0,
    Interactive = 1,
};

enum class AdmitStatus : uint8_t {
    AdmittedImmediate = 0,
    Queued = 1,
    RejectedQueueFull = 2,
    RejectedInvalid = 3,
    RejectedDuplicateId = 4,
};

enum class FinishReason : uint8_t {
    None = 0,
    Eos = 1,
    MaxTokens = 2,
    Aborted = 3,
};

struct BatchRequestSpec {
    uint64_t request_id = 0;
    RequestPriority priority = RequestPriority::Background;
    uint64_t prefix_hash = 0;       // 0 = ungrouped / no shared prefix
    uint32_t prompt_len = 0;        // Initial KV sequence position
    uint32_t max_new_tokens = 128;  // Stop once tokens_generated >= max_new_tokens
    double alpha_est = 0.75;        // Per-request MTP acceptance estimate
};

struct BatchSlot {
    uint64_t request_id = 0;
    RequestPriority priority = RequestPriority::Background;
    uint64_t prefix_hash = 0;
    uint32_t prompt_len = 0;
    uint32_t seq_pos = 0;
    uint32_t tokens_generated = 0;
    uint32_t max_new_tokens = 0;
    uint64_t enqueued_tick = 0;
    uint64_t admitted_tick = 0;
    uint32_t tokens_since_yield = 0;
    uint32_t preemptions = 0;
    double alpha_est = 0.75;
    uint8_t slot_id = 0;
    uint8_t gdp_slot_idx = 0;  // 0 = FP32 anchor (30.19 MiB), 1..7 = FP16 shadow (16.10 MiB)
    bool fairness_protected = false;  // True for the quantum after fairness-age promotion
    bool active = false;
};

struct PendingRequest {
    uint64_t request_id = 0;
    RequestPriority priority = RequestPriority::Background;
    uint64_t prefix_hash = 0;
    uint32_t prompt_len = 0;
    uint32_t seq_pos = 0;
    uint32_t tokens_generated = 0;
    uint32_t max_new_tokens = 0;
    uint64_t enqueued_tick = 0;
    uint32_t wait_steps = 0;
    uint32_t preemptions = 0;
    double alpha_est = 0.75;
    bool valid = false;
};

struct SchedulerConfig {
    bool stream0_fp32_anchor = true;
    bool allow_background_preemption = true;
    bool enable_prefix_grouping = true;
    uint32_t fairness_age_threshold = kDefaultFairnessAgeThreshold;
    uint32_t max_preemptions = kDefaultMaxPreemptions;
    uint32_t quantum_tokens = kDefaultQuantumTokens;  // R11-5: 0 disables voluntary quantum yield
    uint32_t max_active_slots = kMaxSlots;  // Clamped to [1..kMaxSlots]
    adaptive_mtp::AdaptiveMtpKConfig mtp_cfg{};
};

struct SchedulerStats {
    uint64_t total_submitted = 0;
    uint64_t total_admitted = 0;
    uint64_t total_completed_eos = 0;
    uint64_t total_completed_len = 0;
    uint64_t total_aborted = 0;
    uint64_t total_preemptions = 0;
    uint64_t total_quantum_yields = 0;
    uint64_t total_fairness_promotions = 0;
    uint64_t total_prefix_hits = 0;
    uint64_t total_decode_steps = 0;
    uint64_t total_tokens_emitted = 0;
    uint32_t max_observed_batch = 0;
    uint32_t max_observed_wait_steps = 0;
    double sum_batch_size = 0.0;
    double sum_step_latency = 0.0;
    double sum_baseline_b1_latency = 0.0;
};

// ============================================================================
// MoE Expert Union & Adaptive M*(B, alpha) Policy
// ============================================================================

// Saturated power-law MoE expert union for N = B * M tokens routed across
// num_experts experts with top-k routing and Core-v6 Gate-6 exponent gamma:
//   lambda_1 = -E * ln(1 - topk / E)
//   U(N; E)  = E * (1 - exp(-lambda_1 * N^gamma / E))
//
// Calibrated anchors (E=512, topk=10, gamma=0.7325):
//   U(1)  =  10.00
//   U(8)  =  44.29  (~44.3)
//   U(56) = 160.58  (~160.6)
inline double predict_moe_expert_union(
    uint32_t total_tokens,
    uint32_t num_experts = kMoEExpertsFull,
    double topk = kMoETopK,
    double gamma = kMoEGamma) noexcept
{
    if (total_tokens == 0 || num_experts == 0) {
        return 0.0;
    }
    const double e = static_cast<double>(num_experts);
    const double k = std::clamp(topk, 0.0, e - 1e-6);
    if (k <= 0.0) {
        return 0.0;
    }
    const double lambda_1 = -e * std::log(1.0 - (k / e));
    const double scaled = lambda_1 * std::pow(static_cast<double>(total_tokens), gamma);
    return e * (1.0 - std::exp(-scaled / e));
}

// Compute GDP-H3 state + Commit-by-Replay VRAM footprint for (B, M).
// Strictly uses BatchPareto's FP16 shadow / FP32 anchor accounting (no INT8/FP8).
// At M <= 1 (K == 0, non-speculative), zero speculative replay ring is required.
inline void compute_batch_vram_mib(
    uint32_t batch_size,
    uint32_t verify_m,
    bool stream0_fp32_anchor,
    double& out_gdp_state_mib,
    double& out_commit_replay_mib,
    double& out_total_mib) noexcept
{
    using batch_pareto::SharedPrefixBatchPlanner;
    out_gdp_state_mib = SharedPrefixBatchPlanner::gdp_state_footprint_mib(
        batch_size, stream0_fp32_anchor);
    const uint32_t replay_m = (verify_m > 1u) ? verify_m : 0u;
    out_commit_replay_mib = SharedPrefixBatchPlanner::commit_replay_footprint_mib(
        batch_size, replay_m);
    out_total_mib = out_gdp_state_mib + out_commit_replay_mib;
}

// Batched verify+draft step latency anchored on Core-v6 Gate-6 (relative ms).
// At B=1, reduces closely to adaptive_mtp::step_latency(M - 1) while capturing
// finite-expert MoE union saturation U(B*M; E) and per-sequence MTP drafting
// cost c_draft * (M - 1) * B for B > 1.
inline double predict_batch_step_latency(
    uint32_t batch_size,
    uint32_t verify_m,
    uint32_t num_experts = kMoEExpertsFull,
    const adaptive_mtp::AdaptiveMtpKConfig& cfg = {}) noexcept
{
    if (batch_size == 0 || verify_m == 0) {
        return 0.0;
    }
    const uint32_t total_tokens = batch_size * verify_m;
    const double u_bm = predict_moe_expert_union(total_tokens, num_experts, kMoETopK, cfg.gamma);
    const double draft_k = static_cast<double>(verify_m - 1u);
    return cfg.c_base +
           cfg.c_moe * (u_bm / kMoETopK) +
           cfg.c_draft * draft_k * static_cast<double>(batch_size);
}

inline double predict_batch_throughput(
    uint32_t batch_size,
    uint32_t verify_m,
    double alpha,
    uint32_t num_experts = kMoEExpertsFull,
    const adaptive_mtp::AdaptiveMtpKConfig& cfg = {}) noexcept
{
    if (batch_size == 0 || verify_m == 0) {
        return 0.0;
    }
    const double lat = predict_batch_step_latency(batch_size, verify_m, num_experts, cfg);
    if (!(lat > 0.0) || !std::isfinite(lat)) {
        return 0.0;
    }
    const int k = static_cast<int>(verify_m - 1u);
    const double exp_tok_per_seq = adaptive_mtp::expected_accepted_tokens(k, alpha);
    return (static_cast<double>(batch_size) * exp_tok_per_seq) / lat;
}

struct BatchVerifyDecision {
    uint32_t batch_size = 0;               // B (clamped to [0..kMaxSlots])
    uint32_t verify_m = 0;                 // M* in [0..7]
    uint32_t draft_k = 0;                  // K* = max(0, M* - 1)
    uint32_t total_tokens = 0;             // B * M*
    double alpha = 0.75;
    double predicted_moe_union_e352 = 0.0; // U(B*M; E=352)
    double predicted_moe_union_e512 = 0.0; // U(B*M; E=512)
    double gdp_state_mib = 0.0;            // FP32 anchor + FP16 shadows
    double commit_replay_mib = 0.0;        // 0 at M<=1, else B*M*0.85
    double estimated_vram_mib = 0.0;       // gdp_state_mib + commit_replay_mib
    double legacy_ring_savings_mib = 0.0;  // 211.31 - estimated_vram_mib
    double step_latency_units = 0.0;
    double expected_tokens_emitted = 0.0;  // B * E[L(K*, alpha)]
    double aggregate_throughput = 0.0;     // expected_tokens_emitted / step_latency_units
    double speedup_vs_b1_m1 = 0.0;         // aggregate_throughput / tp(1, 1)
    double speedup_vs_b1_opt = 0.0;        // aggregate_throughput / tp(1, M*(1, alpha))
    bool capped_for_expert_union = false;
};

// Adaptive M*(B, alpha) policy:
//   - B == 0: returns empty decision (M = 0)
//   - B == 1: delegates to adaptive_mtp::optimal_k(alpha) + 1 (M in [1..7])
//   - B == 2: caps M <= 2 (K <= 1); forces M = 1 if alpha < 0.45
//   - B >= 3: enforces M = 1 (K = 0, zero MTP over-drafting) so B*M <= 8
//             and MoE expert union stays U <= 44.3 / 512.
inline BatchVerifyDecision choose_batch_verify_width(
    uint32_t batch_size,
    double alpha,
    bool stream0_fp32_anchor = true,
    const adaptive_mtp::AdaptiveMtpKConfig& mtp_cfg = {}) noexcept
{
    BatchVerifyDecision d{};
    const uint32_t b = std::min<uint32_t>(batch_size, kMaxSlots);
    const double a = std::isfinite(alpha) ? std::clamp(alpha, 0.0, 1.0) : mtp_cfg.init_alpha;
    d.batch_size = b;
    d.alpha = a;

    if (b == 0) {
        d.legacy_ring_savings_mib = kLegacyGdpRing7SlotMiB;
        return d;
    }

    const int full_k = adaptive_mtp::optimal_k(a, 6, mtp_cfg);
    const uint32_t full_m = static_cast<uint32_t>(std::clamp(full_k + 1, 1, 7));

    if (b == 1) {
        d.verify_m = full_m;
        d.capped_for_expert_union = false;
    } else if (b == 2) {
        if (a < kLowAlphaB2Threshold) {
            d.verify_m = 1u;
            d.capped_for_expert_union = (full_m > 1u);
        } else {
            const int capped_k = adaptive_mtp::optimal_k(a, 1, mtp_cfg);
            d.verify_m = static_cast<uint32_t>(std::clamp(capped_k + 1, 1, 2));
            d.capped_for_expert_union = (full_m > d.verify_m);
        }
    } else {
        // B in [3..8]: hard M = 1 (K = 0) policy to prevent MoE union explosion.
        d.verify_m = 1u;
        d.capped_for_expert_union = (full_m > 1u);
    }

    d.draft_k = (d.verify_m > 0u) ? (d.verify_m - 1u) : 0u;
    d.total_tokens = b * d.verify_m;
    d.predicted_moe_union_e352 = predict_moe_expert_union(
        d.total_tokens, kMoEExpertsCoreV6, kMoETopK, mtp_cfg.gamma);
    d.predicted_moe_union_e512 = predict_moe_expert_union(
        d.total_tokens, kMoEExpertsFull, kMoETopK, mtp_cfg.gamma);

    compute_batch_vram_mib(b, d.verify_m, stream0_fp32_anchor,
                           d.gdp_state_mib, d.commit_replay_mib, d.estimated_vram_mib);
    d.legacy_ring_savings_mib = kLegacyGdpRing7SlotMiB - d.estimated_vram_mib;

    d.step_latency_units = predict_batch_step_latency(b, d.verify_m, kMoEExpertsFull, mtp_cfg);
    d.expected_tokens_emitted = static_cast<double>(b) *
                                adaptive_mtp::expected_accepted_tokens(static_cast<int>(d.draft_k), a);
    d.aggregate_throughput = (d.step_latency_units > 0.0)
                                 ? (d.expected_tokens_emitted / d.step_latency_units)
                                 : 0.0;

    const double tp_b1_m1 = predict_batch_throughput(1u, 1u, a, kMoEExpertsFull, mtp_cfg);
    const double tp_b1_opt = predict_batch_throughput(1u, full_m, a, kMoEExpertsFull, mtp_cfg);
    d.speedup_vs_b1_m1 = (tp_b1_m1 > 0.0) ? (d.aggregate_throughput / tp_b1_m1) : 0.0;
    d.speedup_vs_b1_opt = (tp_b1_opt > 0.0) ? (d.aggregate_throughput / tp_b1_opt) : 0.0;
    return d;
}

// ============================================================================
// Decode Step Plan (ready for NemoChonkEngine::forward_decode_batch)
// ============================================================================

struct BatchDecodeStepPlan {
    uint32_t active_count = 0;                          // B in [0..8]
    uint32_t verify_m = 0;                              // M* in [0..7]
    uint32_t draft_k = 0;                               // K* = max(0, M* - 1)
    uint32_t total_tokens_this_step = 0;                // B * M*
    std::array<uint8_t, kMaxSlots> slot_ids{};          // Active slot table indices
    std::array<uint32_t, kMaxSlots> seq_positions{};    // Per-slot KV sequence position
    std::array<uint8_t, kMaxSlots> gdp_slot_indices{};  // Per-slot GDP-H3 state slot (0=FP32, 1..7=FP16)
    std::array<uint64_t, kMaxSlots> request_ids{};      // Per-slot request ID
    std::array<uint64_t, kMaxSlots> prefix_hashes{};    // Per-slot prefix hash
    double gdp_state_mib = 0.0;
    double commit_replay_mib = 0.0;
    double estimated_vram_mib = 0.0;
    double predicted_moe_union = 0.0;                   // U(B*M; E=512)
    double predicted_moe_union_e352 = 0.0;              // U(B*M; E=352)
    double predicted_speedup_vs_b1 = 0.0;               // vs (B=1, M=1)
    double predicted_speedup_vs_b1_opt = 0.0;           // vs (B=1, M*(alpha))
    uint32_t shared_prefix_groups = 0;                  // Distinct non-zero prefix hashes in batch
    uint32_t prefix_cache_hits = 0;                     // Extra slots sharing a prefix hash
    uint32_t admitted_this_step = 0;
    uint32_t preempted_this_step = 0;
    uint32_t quantum_yields_this_step = 0;
    bool valid = false;
};

// ============================================================================
// Fixed-Capacity Continuous Batch Slot Table Scheduler
// ============================================================================

class ContinuousBatchScheduler {
public:
    explicit ContinuousBatchScheduler(const SchedulerConfig& cfg = {}) noexcept
        : cfg_(cfg)
    {
        cfg_.max_active_slots = std::clamp<uint32_t>(cfg_.max_active_slots, 1u, kMaxSlots);
        reset();
    }

    void reset() noexcept {
        for (uint32_t i = 0; i < kMaxSlots; ++i) {
            slots_[i] = BatchSlot{};
            slots_[i].slot_id = static_cast<uint8_t>(i);
            slots_[i].gdp_slot_idx = static_cast<uint8_t>(i);
            gdp_slot_in_use_[i] = false;
        }
        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            queue_[i] = PendingRequest{};
        }
        active_count_ = 0;
        queued_count_ = 0;
        tick_ = 0;
        stats_ = SchedulerStats{};
    }

    // Non-blocking request submission. Admits immediately only if a slot is free,
    // no higher-priority/aged request is waiting, and queue is empty; otherwise
    // places the request into the fixed-capacity pending queue so prefix-hash
    // affinity grouping and fairness ordering apply cleanly on plan_decode_step().
    AdmitStatus submit_request(const BatchRequestSpec& spec) noexcept {
        if (spec.request_id == 0 || spec.max_new_tokens == 0) {
            return AdmitStatus::RejectedInvalid;
        }
        if (contains_request_id(spec.request_id)) {
            return AdmitStatus::RejectedDuplicateId;
        }

        const double alpha = std::isfinite(spec.alpha_est)
                                 ? std::clamp(spec.alpha_est, 0.0, 1.0)
                                 : cfg_.mtp_cfg.init_alpha;

        // Direct immediate admission when a slot is free and no backlog competes.
        if (active_count_ < cfg_.max_active_slots && queued_count_ == 0) {
            const int free_idx = find_free_slot();
            if (free_idx >= 0) {
                PendingRequest tmp{};
                tmp.request_id = spec.request_id;
                tmp.priority = spec.priority;
                tmp.prefix_hash = spec.prefix_hash;
                tmp.prompt_len = spec.prompt_len;
                tmp.seq_pos = spec.prompt_len;
                tmp.tokens_generated = 0;
                tmp.max_new_tokens = spec.max_new_tokens;
                tmp.enqueued_tick = tick_;
                tmp.wait_steps = 0;
                tmp.preemptions = 0;
                tmp.alpha_est = alpha;
                tmp.valid = true;

                ++stats_.total_submitted;
                place_in_slot(static_cast<uint8_t>(free_idx), tmp, /*is_prefix_hit=*/check_prefix_active(spec.prefix_hash));
                return AdmitStatus::AdmittedImmediate;
            }
        }

        // Enqueue into fixed-capacity pending queue.
        const int q_idx = find_free_queue_entry();
        if (q_idx < 0) {
            return AdmitStatus::RejectedQueueFull;
        }
        auto& q = queue_[static_cast<size_t>(q_idx)];
        q.request_id = spec.request_id;
        q.priority = spec.priority;
        q.prefix_hash = spec.prefix_hash;
        q.prompt_len = spec.prompt_len;
        q.seq_pos = spec.prompt_len;
        q.tokens_generated = 0;
        q.max_new_tokens = spec.max_new_tokens;
        q.enqueued_tick = tick_;
        q.wait_steps = 0;
        q.preemptions = 0;
        q.alpha_est = alpha;
        q.valid = true;
        ++queued_count_;
        ++stats_.total_submitted;
        return AdmitStatus::Queued;
    }

    // Immediate graceful abort of an active or queued request with instant slot recycling.
    bool abort_request(uint64_t request_id) noexcept {
        if (request_id == 0) {
            return false;
        }
        for (uint32_t i = 0; i < kMaxSlots; ++i) {
            if (slots_[i].active && slots_[i].request_id == request_id) {
                release_slot(static_cast<uint8_t>(i));
                ++stats_.total_aborted;
                return true;
            }
        }
        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            if (queue_[i].valid && queue_[i].request_id == request_id) {
                queue_[i] = PendingRequest{};
                --queued_count_;
                ++stats_.total_aborted;
                return true;
            }
        }
        return false;
    }

    // Complete an active slot immediately (e.g. EOS or max_new_tokens) and recycle it.
    bool complete_slot(uint8_t slot_id, FinishReason reason = FinishReason::Eos) noexcept {
        if (slot_id >= kMaxSlots || !slots_[slot_id].active) {
            return false;
        }
        release_slot(slot_id);
        if (reason == FinishReason::Aborted) {
            ++stats_.total_aborted;
        } else if (reason == FinishReason::MaxTokens) {
            ++stats_.total_completed_len;
        } else {
            ++stats_.total_completed_eos;
        }
        return true;
    }

    // Runs admission, optional interactive preemption, fairness aging, prefix-hash
    // affinity grouping, and emits a compact zero-allocation BatchDecodeStepPlan.
    BatchDecodeStepPlan plan_decode_step() noexcept {
        BatchDecodeStepPlan plan{};
        ++tick_;

        // 1. Age all queued requests so waiting Background requests never starve.
        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            if (queue_[i].valid) {
                ++queue_[i].wait_steps;
                if (queue_[i].wait_steps > stats_.max_observed_wait_steps) {
                    stats_.max_observed_wait_steps = queue_[i].wait_steps;
                }
            }
        }

        // 2. Fill all free slots using fairness aging -> priority -> prefix affinity -> FIFO.
        while (active_count_ < cfg_.max_active_slots && queued_count_ > 0) {
            const int free_idx = find_free_slot();
            if (free_idx < 0) {
                break;
            }
            bool promoted_by_age = false;
            const int pick = select_next_pending_index(promoted_by_age);
            if (pick < 0) {
                break;
            }
            const PendingRequest req = queue_[static_cast<size_t>(pick)];
            queue_[static_cast<size_t>(pick)] = PendingRequest{};
            --queued_count_;

            const bool prefix_hit = check_prefix_active(req.prefix_hash);
            if (promoted_by_age) {
                ++stats_.total_fairness_promotions;
            }
            place_in_slot(static_cast<uint8_t>(free_idx), req, prefix_hit, promoted_by_age);
            ++plan.admitted_this_step;
        }

        // 3. Optional Interactive preemption: if all active slots are full, an
        //    Interactive request is waiting, and a preemptable Background slot exists,
        //    park that Background request back into the pending queue (zero lost tokens)
        //    and admit the Interactive request into its freed slot.
        if (cfg_.allow_background_preemption && queued_count_ > 0) {
            while (true) {
                const int inter_q = find_waiting_interactive_index();
                if (inter_q < 0) {
                    break;
                }
                const int victim = find_preemptable_background_slot();
                if (victim < 0) {
                    break;
                }
                // Move victim back into the queue slot vacated by inter_q (zero extra space needed).
                const PendingRequest incoming = queue_[static_cast<size_t>(inter_q)];
                const BatchSlot vslot = slots_[static_cast<size_t>(victim)];
                release_slot(static_cast<uint8_t>(victim));

                PendingRequest parked{};
                parked.request_id = vslot.request_id;
                parked.priority = vslot.priority;
                parked.prefix_hash = vslot.prefix_hash;
                parked.prompt_len = vslot.prompt_len;
                parked.seq_pos = vslot.seq_pos;
                parked.tokens_generated = vslot.tokens_generated;
                parked.max_new_tokens = vslot.max_new_tokens;
                parked.enqueued_tick = vslot.enqueued_tick;
                parked.wait_steps = 0;
                parked.preemptions = vslot.preemptions + 1u;
                parked.alpha_est = vslot.alpha_est;
                parked.valid = true;

                queue_[static_cast<size_t>(inter_q)] = parked;
                ++stats_.total_preemptions;
                ++plan.preempted_this_step;

                const bool prefix_hit = check_prefix_active(incoming.prefix_hash);
                place_in_slot(static_cast<uint8_t>(victim), incoming, prefix_hit, /*fairness_protected=*/false);
                ++plan.admitted_this_step;
            }
        }

        // 4. R11-5 quantum-yield fairness rotation: when active slots are saturated
        //    and a slot has consumed >= quantum_tokens, rotate it fairly with a waiting
        //    sequence of equal-or-higher priority (or any fairness-aged waiter).
        //    Voluntary quantum yields do NOT count against max_preemptions so
        //    all-Interactive saturation can never starve waiting sequences.
        if (cfg_.quantum_tokens > 0u && queued_count_ > 0u &&
            active_count_ >= cfg_.max_active_slots) {
            std::array<bool, kMaxQueueDepth> just_yielded{};
            while (true) {
                bool waiter_aged = false;
                const int waiter_q = find_quantum_yield_waiter_index(just_yielded, waiter_aged);
                if (waiter_q < 0) {
                    break;
                }
                const RequestPriority waiter_prio = queue_[static_cast<size_t>(waiter_q)].priority;
                const int victim = find_quantum_yield_victim_slot(waiter_aged, waiter_prio);
                if (victim < 0) {
                    break;
                }

                const PendingRequest incoming = queue_[static_cast<size_t>(waiter_q)];
                const BatchSlot vslot = slots_[static_cast<size_t>(victim)];
                release_slot(static_cast<uint8_t>(victim));

                PendingRequest parked{};
                parked.request_id = vslot.request_id;
                parked.priority = vslot.priority;
                parked.prefix_hash = vslot.prefix_hash;
                parked.prompt_len = vslot.prompt_len;
                parked.seq_pos = vslot.seq_pos;
                parked.tokens_generated = vslot.tokens_generated;
                parked.max_new_tokens = vslot.max_new_tokens;
                parked.enqueued_tick = vslot.enqueued_tick;
                parked.wait_steps = 0u;
                parked.preemptions = vslot.preemptions;  // Voluntary yield never counts against max_preemptions
                parked.alpha_est = vslot.alpha_est;
                parked.valid = true;

                queue_[static_cast<size_t>(waiter_q)] = parked;
                just_yielded[static_cast<size_t>(waiter_q)] = true;
                ++stats_.total_quantum_yields;
                ++plan.quantum_yields_this_step;
                if (waiter_aged && incoming.priority == RequestPriority::Background) {
                    ++stats_.total_fairness_promotions;
                }

                const bool prefix_hit = check_prefix_active(incoming.prefix_hash);
                const bool protect_bg = waiter_aged && incoming.priority == RequestPriority::Background;
                place_in_slot(static_cast<uint8_t>(victim), incoming, prefix_hit, protect_bg);
                ++plan.admitted_this_step;
            }
        }

        if (active_count_ == 0) {
            return plan;
        }

        // 5. Populate compact dispatch arrays and compute batch acceptance estimate.
        //    For B==2 we use the conservative minimum alpha across active slots so we
        //    never over-draft a hard stream; for B>=3 policy forces M=1 regardless.
        double min_alpha = 1.0;
        uint32_t out_idx = 0;
        std::array<uint64_t, kMaxSlots> seen_hashes{};
        uint32_t seen_count = 0;
        uint32_t prefix_hits = 0;

        for (uint32_t i = 0; i < kMaxSlots; ++i) {
            const auto& s = slots_[i];
            if (!s.active) {
                continue;
            }
            plan.slot_ids[out_idx] = s.slot_id;
            plan.seq_positions[out_idx] = s.seq_pos;
            plan.gdp_slot_indices[out_idx] = s.gdp_slot_idx;
            plan.request_ids[out_idx] = s.request_id;
            plan.prefix_hashes[out_idx] = s.prefix_hash;
            min_alpha = std::min(min_alpha, s.alpha_est);

            if (s.prefix_hash != 0) {
                bool found = false;
                for (uint32_t h = 0; h < seen_count; ++h) {
                    if (seen_hashes[h] == s.prefix_hash) {
                        found = true;
                        break;
                    }
                }
                if (found) {
                    ++prefix_hits;
                } else {
                    seen_hashes[seen_count++] = s.prefix_hash;
                }
            }
            ++out_idx;
        }

        const BatchVerifyDecision dec = choose_batch_verify_width(
            out_idx, min_alpha, cfg_.stream0_fp32_anchor, cfg_.mtp_cfg);

        plan.active_count = out_idx;
        plan.verify_m = dec.verify_m;
        plan.draft_k = dec.draft_k;
        plan.total_tokens_this_step = dec.total_tokens;
        plan.gdp_state_mib = dec.gdp_state_mib;
        plan.commit_replay_mib = dec.commit_replay_mib;
        plan.estimated_vram_mib = dec.estimated_vram_mib;
        plan.predicted_moe_union = dec.predicted_moe_union_e512;
        plan.predicted_moe_union_e352 = dec.predicted_moe_union_e352;
        plan.predicted_speedup_vs_b1 = dec.speedup_vs_b1_m1;
        plan.predicted_speedup_vs_b1_opt = dec.speedup_vs_b1_opt;
        plan.shared_prefix_groups = seen_count;
        plan.prefix_cache_hits = prefix_hits;
        plan.valid = true;

        ++stats_.total_decode_steps;
        if (out_idx > stats_.max_observed_batch) {
            stats_.max_observed_batch = out_idx;
        }
        stats_.sum_batch_size += static_cast<double>(out_idx);
        stats_.sum_step_latency += dec.step_latency_units;
        stats_.sum_baseline_b1_latency +=
            static_cast<double>(out_idx) *
            predict_batch_step_latency(1u, 1u, kMoEExpertsFull, cfg_.mtp_cfg);
        return plan;
    }

    // Commits step progress for all slots in `plan`, immediately recycling any slot
    // that hit EOS or reached `max_new_tokens`. Returns the number of slots finished.
    uint32_t commit_step(
        const BatchDecodeStepPlan& plan,
        const std::array<uint32_t, kMaxSlots>& accepted_tokens_by_index,
        const std::array<bool, kMaxSlots>& eos_by_index) noexcept
    {
        if (!plan.valid) {
            return 0;
        }
        uint32_t finished = 0;
        for (uint32_t idx = 0; idx < plan.active_count; ++idx) {
            const uint8_t sid = plan.slot_ids[idx];
            if (sid >= kMaxSlots || !slots_[sid].active) {
                continue;
            }
            if (slots_[sid].request_id != plan.request_ids[idx]) {
                // Slot was aborted/recycled between plan and commit; skip safely.
                continue;
            }
            auto& s = slots_[sid];
            const uint32_t remaining = (s.tokens_generated < s.max_new_tokens)
                                           ? (s.max_new_tokens - s.tokens_generated)
                                           : 0u;
            const uint32_t emitted = std::min(accepted_tokens_by_index[idx], remaining);
            s.seq_pos += emitted;
            s.tokens_generated += emitted;
            s.tokens_since_yield += emitted;
            stats_.total_tokens_emitted += emitted;

            if (eos_by_index[idx]) {
                release_slot(sid);
                ++stats_.total_completed_eos;
                ++finished;
            } else if (s.tokens_generated >= s.max_new_tokens) {
                release_slot(sid);
                ++stats_.total_completed_len;
                ++finished;
            }
        }
        return finished;
    }

    // Convenience commit overload when every active slot emits `tokens_per_slot`
    // (default 1 for M=1 decode) with no EOS.
    uint32_t commit_step(
        const BatchDecodeStepPlan& plan,
        uint32_t tokens_per_slot = 1u) noexcept
    {
        std::array<uint32_t, kMaxSlots> acc{};
        std::array<bool, kMaxSlots> eos{};
        for (uint32_t i = 0; i < plan.active_count; ++i) {
            acc[i] = tokens_per_slot;
            eos[i] = false;
        }
        return commit_step(plan, acc, eos);
    }

    // Accessors
    uint32_t active_count() const noexcept { return active_count_; }
    uint32_t queued_count() const noexcept { return queued_count_; }
    uint64_t current_tick() const noexcept { return tick_; }
    const SchedulerConfig& config() const noexcept { return cfg_; }
    const SchedulerStats& stats() const noexcept { return stats_; }
    const BatchSlot& slot(uint8_t slot_id) const noexcept { return slots_[slot_id]; }
    const std::array<BatchSlot, kMaxSlots>& slots() const noexcept { return slots_; }

    // Conservation invariant check: submitted == active + queued + completed + aborted.
    bool verify_invariants() const noexcept {
        uint32_t cnt_active = 0;
        std::array<bool, kMaxSlots> seen_gdp{};
        for (uint32_t i = 0; i < kMaxSlots; ++i) {
            if (!slots_[i].active) {
                if (gdp_slot_in_use_[i]) {
                    return false;
                }
                continue;
            }
            ++cnt_active;
            if (slots_[i].request_id == 0 || slots_[i].gdp_slot_idx >= kMaxSlots) {
                return false;
            }
            if (seen_gdp[slots_[i].gdp_slot_idx] || !gdp_slot_in_use_[slots_[i].gdp_slot_idx]) {
                return false;
            }
            seen_gdp[slots_[i].gdp_slot_idx] = true;
            // Disjointness across active slots.
            for (uint32_t j = i + 1; j < kMaxSlots; ++j) {
                if (slots_[j].active && slots_[j].request_id == slots_[i].request_id) {
                    return false;
                }
            }
        }
        uint32_t cnt_queued = 0;
        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            if (!queue_[i].valid) {
                continue;
            }
            ++cnt_queued;
            if (queue_[i].request_id == 0) {
                return false;
            }
            for (uint32_t j = 0; j < kMaxSlots; ++j) {
                if (slots_[j].active && slots_[j].request_id == queue_[i].request_id) {
                    return false;
                }
            }
            for (uint32_t j = i + 1; j < kMaxQueueDepth; ++j) {
                if (queue_[j].valid && queue_[j].request_id == queue_[i].request_id) {
                    return false;
                }
            }
        }
        if (cnt_active != active_count_ || cnt_queued != queued_count_) {
            return false;
        }
        if (cnt_active > cfg_.max_active_slots) {
            return false;
        }
        const uint64_t done = stats_.total_completed_eos + stats_.total_completed_len + stats_.total_aborted;
        return stats_.total_submitted == (done + cnt_active + cnt_queued);
    }

    double average_batch_size() const noexcept {
        return (stats_.total_decode_steps > 0)
                   ? (stats_.sum_batch_size / static_cast<double>(stats_.total_decode_steps))
                   : 0.0;
    }

    double aggregate_speedup_vs_serial_b1() const noexcept {
        return (stats_.sum_step_latency > 0.0)
                   ? (stats_.sum_baseline_b1_latency / stats_.sum_step_latency)
                   : 0.0;
    }

private:
    bool contains_request_id(uint64_t request_id) const noexcept {
        for (uint32_t i = 0; i < kMaxSlots; ++i) {
            if (slots_[i].active && slots_[i].request_id == request_id) {
                return true;
            }
        }
        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            if (queue_[i].valid && queue_[i].request_id == request_id) {
                return true;
            }
        }
        return false;
    }

    int find_free_slot() const noexcept {
        // Always prefer lowest slot index so slot 0 (FP32 anchor) stays populated.
        for (uint32_t i = 0; i < cfg_.max_active_slots; ++i) {
            if (!slots_[i].active) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    int find_free_queue_entry() const noexcept {
        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            if (!queue_[i].valid) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    bool check_prefix_active(uint64_t prefix_hash) const noexcept {
        if (prefix_hash == 0) {
            return false;
        }
        for (uint32_t i = 0; i < kMaxSlots; ++i) {
            if (slots_[i].active && slots_[i].prefix_hash == prefix_hash) {
                return true;
            }
        }
        return false;
    }

    uint32_t count_queued_with_prefix(uint64_t prefix_hash, RequestPriority prio) const noexcept {
        if (prefix_hash == 0) {
            return 0;
        }
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            if (queue_[i].valid && queue_[i].priority == prio && queue_[i].prefix_hash == prefix_hash) {
                ++cnt;
            }
        }
        return cnt;
    }

    bool is_fairness_aged(const PendingRequest& r) const noexcept {
        return (cfg_.fairness_age_threshold > 0 && r.wait_steps >= cfg_.fairness_age_threshold) ||
               (r.preemptions >= cfg_.max_preemptions && cfg_.max_preemptions > 0);
    }

    // Order:
    //   1. Fairness-aged queued request (oldest wait_steps first, FIFO tie-break)
    //   2. Highest priority tier present (Interactive > Background)
    //   3. Prefix-hash affinity (matches active slot > largest queued group > ungrouped)
    //   4. FIFO (earliest enqueued_tick, lowest request_id)
    int select_next_pending_index(bool& out_promoted_by_age) const noexcept {
        out_promoted_by_age = false;

        // 1. Check fairness-aged requests first so Background never starves.
        int aged_best = -1;
        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            const auto& r = queue_[i];
            if (!r.valid || !is_fairness_aged(r)) {
                continue;
            }
            if (aged_best < 0) {
                aged_best = static_cast<int>(i);
            } else {
                const auto& b = queue_[static_cast<size_t>(aged_best)];
                if (r.wait_steps > b.wait_steps ||
                    (r.wait_steps == b.wait_steps && r.enqueued_tick < b.enqueued_tick) ||
                    (r.wait_steps == b.wait_steps && r.enqueued_tick == b.enqueued_tick &&
                     r.request_id < b.request_id)) {
                    aged_best = static_cast<int>(i);
                }
            }
        }
        if (aged_best >= 0) {
            out_promoted_by_age = (queue_[static_cast<size_t>(aged_best)].priority == RequestPriority::Background);
            return aged_best;
        }

        // 2. Determine highest priority class waiting.
        bool has_interactive = false;
        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            if (queue_[i].valid && queue_[i].priority == RequestPriority::Interactive) {
                has_interactive = true;
                break;
            }
        }
        const RequestPriority target_prio = has_interactive
                                                ? RequestPriority::Interactive
                                                : RequestPriority::Background;

        // 3 & 4. Score candidates within target_prio by prefix affinity, then FIFO.
        int best_idx = -1;
        int best_active_match = -1;
        uint32_t best_group_size = 0;

        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            const auto& r = queue_[i];
            if (!r.valid || r.priority != target_prio) {
                continue;
            }
            const int active_match = (cfg_.enable_prefix_grouping && check_prefix_active(r.prefix_hash)) ? 1 : 0;
            const uint32_t group_sz = cfg_.enable_prefix_grouping
                                          ? count_queued_with_prefix(r.prefix_hash, target_prio)
                                          : 0u;
            if (best_idx < 0) {
                best_idx = static_cast<int>(i);
                best_active_match = active_match;
                best_group_size = group_sz;
                continue;
            }
            const auto& b = queue_[static_cast<size_t>(best_idx)];
            bool better = false;
            if (active_match != best_active_match) {
                better = (active_match > best_active_match);
            } else if (active_match == 0 && group_sz != best_group_size) {
                better = (group_sz > best_group_size);
            } else if (r.enqueued_tick != b.enqueued_tick) {
                better = (r.enqueued_tick < b.enqueued_tick);
            } else {
                better = (r.request_id < b.request_id);
            }
            if (better) {
                best_idx = static_cast<int>(i);
                best_active_match = active_match;
                best_group_size = group_sz;
            }
        }
        return best_idx;
    }

    int find_waiting_interactive_index() const noexcept {
        int best = -1;
        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            const auto& r = queue_[i];
            if (!r.valid || r.priority != RequestPriority::Interactive) {
                continue;
            }
            if (best < 0 || r.enqueued_tick < queue_[static_cast<size_t>(best)].enqueued_tick ||
                (r.enqueued_tick == queue_[static_cast<size_t>(best)].enqueued_tick &&
                 r.request_id < queue_[static_cast<size_t>(best)].request_id)) {
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    int find_preemptable_background_slot() const noexcept {
        int victim = -1;
        for (uint32_t i = 0; i < kMaxSlots; ++i) {
            const auto& s = slots_[i];
            if (!s.active || s.priority != RequestPriority::Background || s.fairness_protected) {
                continue;
            }
            if (s.preemptions >= cfg_.max_preemptions) {
                continue;
            }
            // Prefer preempting the most recently admitted / least-progress Background slot.
            if (victim < 0 ||
                s.tokens_generated < slots_[static_cast<size_t>(victim)].tokens_generated ||
                (s.tokens_generated == slots_[static_cast<size_t>(victim)].tokens_generated &&
                 s.admitted_tick > slots_[static_cast<size_t>(victim)].admitted_tick)) {
                victim = static_cast<int>(i);
            }
        }
        return victim;
    }

    int find_quantum_yield_waiter_index(
        const std::array<bool, kMaxQueueDepth>& just_yielded,
        bool& out_is_aged) const noexcept
    {
        out_is_aged = false;
        int best_aged = -1;
        int best_prio = -1;

        for (uint32_t i = 0; i < kMaxQueueDepth; ++i) {
            if (just_yielded[static_cast<size_t>(i)]) {
                continue;
            }
            const auto& r = queue_[static_cast<size_t>(i)];
            if (!r.valid) {
                continue;
            }
            if (is_fairness_aged(r)) {
                if (best_aged < 0) {
                    best_aged = static_cast<int>(i);
                } else {
                    const auto& b = queue_[static_cast<size_t>(best_aged)];
                    if (r.wait_steps > b.wait_steps ||
                        (r.wait_steps == b.wait_steps && r.enqueued_tick < b.enqueued_tick) ||
                        (r.wait_steps == b.wait_steps && r.enqueued_tick == b.enqueued_tick &&
                         r.request_id < b.request_id)) {
                        best_aged = static_cast<int>(i);
                    }
                }
                continue;
            }
            if (best_prio < 0) {
                best_prio = static_cast<int>(i);
            } else {
                const auto& b = queue_[static_cast<size_t>(best_prio)];
                if (static_cast<uint8_t>(r.priority) > static_cast<uint8_t>(b.priority) ||
                    (r.priority == b.priority && r.enqueued_tick < b.enqueued_tick) ||
                    (r.priority == b.priority && r.enqueued_tick == b.enqueued_tick &&
                     r.request_id < b.request_id)) {
                    best_prio = static_cast<int>(i);
                }
            }
        }

        if (best_aged >= 0) {
            out_is_aged = true;
            return best_aged;
        }
        return best_prio;
    }

    int find_quantum_yield_victim_slot(bool waiter_is_aged, RequestPriority waiter_prio) const noexcept {
        int victim = -1;
        for (uint32_t i = 0; i < cfg_.max_active_slots; ++i) {
            const auto& s = slots_[i];
            if (!s.active || s.tokens_since_yield < cfg_.quantum_tokens) {
                continue;
            }
            if (!waiter_is_aged &&
                static_cast<uint8_t>(s.priority) > static_cast<uint8_t>(waiter_prio)) {
                continue;
            }
            if (victim < 0) {
                victim = static_cast<int>(i);
                continue;
            }
            const auto& v = slots_[static_cast<size_t>(victim)];
            if (s.tokens_since_yield > v.tokens_since_yield ||
                (s.tokens_since_yield == v.tokens_since_yield &&
                 static_cast<uint8_t>(s.priority) < static_cast<uint8_t>(v.priority)) ||
                (s.tokens_since_yield == v.tokens_since_yield &&
                 s.priority == v.priority &&
                 s.admitted_tick < v.admitted_tick)) {
                victim = static_cast<int>(i);
            }
        }
        return victim;
    }

    void place_in_slot(
        uint8_t slot_id,
        const PendingRequest& req,
        bool is_prefix_hit,
        bool fairness_protected = false) noexcept {
        auto& s = slots_[slot_id];
        s.request_id = req.request_id;
        s.priority = req.priority;
        s.prefix_hash = req.prefix_hash;
        s.prompt_len = req.prompt_len;
        s.seq_pos = req.seq_pos;
        s.tokens_generated = req.tokens_generated;
        s.max_new_tokens = req.max_new_tokens;
        s.enqueued_tick = req.enqueued_tick;
        s.admitted_tick = tick_;
        s.tokens_since_yield = 0u;
        s.preemptions = req.preemptions;
        s.alpha_est = req.alpha_est;
        s.slot_id = slot_id;
        s.gdp_slot_idx = slot_id;
        s.fairness_protected = fairness_protected;
        s.active = true;
        gdp_slot_in_use_[slot_id] = true;
        ++active_count_;
        ++stats_.total_admitted;
        if (is_prefix_hit) {
            ++stats_.total_prefix_hits;
        }
    }

    void release_slot(uint8_t slot_id) noexcept {
        gdp_slot_in_use_[slot_id] = false;
        slots_[slot_id] = BatchSlot{};
        slots_[slot_id].slot_id = slot_id;
        slots_[slot_id].gdp_slot_idx = slot_id;
        if (active_count_ > 0) {
            --active_count_;
        }
    }

    SchedulerConfig cfg_{};
    std::array<BatchSlot, kMaxSlots> slots_{};
    std::array<bool, kMaxSlots> gdp_slot_in_use_{};
    std::array<PendingRequest, kMaxQueueDepth> queue_{};
    uint32_t active_count_ = 0;
    uint32_t queued_count_ = 0;
    uint64_t tick_ = 0;
    SchedulerStats stats_{};
};

}  // namespace hf::nemochonk::batch_sched
