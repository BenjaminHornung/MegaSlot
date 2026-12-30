#pragma once

// Wave-98 T1 — Deliverable 1: Complete Outer Server HSR Macro-Draft/Verify Loop
// Pure C++20 header (zero CUDA/HIP dependencies; ASan/UBSan/LSan clean).
//
// Implements the live end-to-end Horizon-Speculative Retrieval (HSR) macro-round:
//   1. Solve optimal horizon K_1^* via HsrDinkelbachController (fail-closed if < 4).
//   2. Pre-draw deterministic per-step seeds S_0 .. S_{K_1^*} BEFORE drafting
//      (exact mirror of nemochonk_kernels.cuh::sampler_packed_row_seed for zero DICE seed lag).
//   3. Snapshot exact GDP3 SSM+conv state into unused d_shared_big_ tail (~36 us; fail-closed).
//   4. Enable VRAM-only mFlashKV-GPU DSA mode (T_scan = 0 ms) guarded by RAII scope guard
//      guaranteeing restore even on exception or cancellation.
//   5. Draft up to K_1^* tokens, monitoring query-cosine drift (delta_r >= drift_tau or NaN)
//      and stop/EOS barriers for early flush.
//   6. Restore exact GDP snapshot + rewind cur_pos_ to pos_start, then verify all L <= K_1^*
//      drafted tokens in ONE exact Full-1M..8M parallel pass (or bounded chunks <= max_verify_k
//      if !single_pass_only, guaranteeing ZERO out-of-bounds dispatch).
//   7. Update HsrDinkelbachController EMAs (T_scan, T_fast, alpha_HSR) and telemetry counters.
//
// Exactness invariant (TVD = 0):
//   - T = 0 (greedy): 100% bit-exact to unaccelerated Full-1M..8M decoding.
//   - T > 0 (coupled DICE): identical pre-drawn noise field on draft & verify, TVD = 0.0.
//   - Default OFF (NEFON_HSR_HORIZON_SPEC=0): zero runtime overhead, zero allocations.

#include "nemochonk_hsr_controller.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>

namespace hf::nemochonk::hsr {

// Strict per-round fail-closed eligibility gate (pure C++20; zero CUDA/HIP deps).
inline constexpr bool resolve_hsr_round_eligible_gate(
    bool hsr_env_enabled,
    bool engine_hsr_eligible,
    bool return_logprobs,
    int  top_logprobs,
    bool specsplice_k12_enabled,
    bool grammar_spec_pack_enabled,
    bool batch_slab_mode,
    bool in_guest_mode,
    bool step_grammar_or_constrained,
    bool deepconf_active,
    bool force_tool_active,
    bool clm_residual_here,
    bool has_penalties_or_bias,
    bool persistent_or_nowait,
    bool think_loop_or_due) noexcept
{
    return hsr_env_enabled &&
           engine_hsr_eligible &&
           !return_logprobs &&
           top_logprobs <= 0 &&
           !specsplice_k12_enabled &&
           !grammar_spec_pack_enabled &&
           !batch_slab_mode &&
           !in_guest_mode &&
           !step_grammar_or_constrained &&
           !deepconf_active &&
           !force_tool_active &&
           !clm_residual_here &&
           !has_penalties_or_bias &&
           !persistent_or_nowait &&
           !think_loop_or_due;
}

// Exact bit-for-bit mirror of nemochonk_kernels.cuh::kSamplerRowMix.
inline constexpr uint64_t kHsrSamplerRowMix = 0x517cc1b727220a95ULL;

// Derives an independent per-chunk base seed for multi-chunk verify_chunk(step_offset).
// For step_offset == 0 (single-pass or chunk 0), returns round_seed unchanged; for step_offset > 0,
// mixes step_offset via splitmix64 so subsequent chunks never reuse Chunk 0's Gumbel noise (W99-Carbon-2 P1-2).
inline constexpr uint64_t hsr_derive_chunk_round_seed(
    uint64_t round_seed, int step_offset) noexcept
{
    return (step_offset <= 0)
        ? round_seed
        : splitmix64(round_seed ^
                     (static_cast<uint64_t>(step_offset) * 0x9E3779B97F4A7C15ULL) ^
                     0xA5A5A5A55A5A5A5AULL);
}

// Derives draft-step seed S_j so that a 1-row eval_step_sampled (local m=0) evaluates the
// exact same Gumbel-Max field as row local_row of verify_draft_tokens_sampled(sp.rng_seed = chunk_seed):
//   S_j ^ ((0 + 1) * kHsrSamplerRowMix) == chunk_seed ^ ((local_row + 1) * kHsrSamplerRowMix).
inline constexpr uint64_t hsr_derive_step_seed(uint64_t round_seed, int step_idx) noexcept {
    return round_seed ^
           kHsrSamplerRowMix ^
           (static_cast<uint64_t>(step_idx + 1) * kHsrSamplerRowMix);
}

// Chunk-aligned coupled step seed for multi-chunk HSR verification (stride = max_verify_k + 1):
// every step j is verified in chunk c = j / (max_verify_k + 1) at chunk_base = c * (max_verify_k + 1)
// and local row r = j % (max_verify_k + 1). Both draft_step(m=0, seed=S_j) and verify_chunk(m=r,
// seed=hsr_derive_chunk_round_seed(round_seed, chunk_base)) evaluate the exact same
// sampler_hash_gumbel key with zero seed reuse across chunks.
inline constexpr uint64_t hsr_derive_step_seed_chunked(
    uint64_t round_seed, int step_idx, int max_verify_k) noexcept
{
    const int stride = (max_verify_k >= 1) ? (max_verify_k + 1) : 1;
    const int chunk_base = (step_idx / stride) * stride;
    const int local_row = step_idx % stride;
    const uint64_t chunk_seed = hsr_derive_chunk_round_seed(round_seed, chunk_base);
    return hsr_derive_step_seed(chunk_seed, local_row);
}

// Physical Box64/linear T_scan seed estimate (ms) used ONLY until the first real HSR round
// populates t_scan_ema_ms_ from wall-clock verify latency.
inline double estimate_hsr_t_scan_ms(
    int64_t cur_pos,
    int64_t hot_vram_tokens,
    bool spilled,
    bool box64_active) noexcept
{
    if (!spilled || cur_pos <= 0) return 0.0;
    const int64_t spilled_toks = (hot_vram_tokens > 0 && cur_pos > hot_vram_tokens)
        ? (cur_pos - hot_vram_tokens)
        : cur_pos;
    if (spilled_toks <= 0) return 0.0;
    // 8 DSA layers * 72 B/tok = 576 B/tok cold IdxK @ ~20 GB/s effective PCIe 4.0 x16.
    // Box64-30% keeps ~30% of cold blocks active (ZOOMOUT_NEON2 §5.2: ~8.2 ms @ 1M, ~65.6 ms @ 8M).
    const double active_frac = box64_active ? 0.30 : 1.0;
    return static_cast<double>(spilled_toks) * 576.0 * active_frac * (1.0 / 20.0e6);
}

struct HsrRoundRequest {
    int64_t  pending_token    = 0;
    int32_t  pos_start        = 0;
    bool     post_spill       = false;
    int      max_emit         = 0;     // min(rem_toks, ctx_cap - pos_start)
    int      think_headroom   = -1;    // < 0 means unbounded; else max tokens before think limit
    int      max_verify_k     = 0;     // engine verify_capacity() (>= 1 required)
    bool     single_pass_only = true;  // true: clamp k1_eff <= max_verify_k (1 Full-8M pass)
    float    temperature      = 0.0f;
    float    drift_tau        = kDefaultDriftTau;
    uint64_t* rng_state       = nullptr;
    std::function<bool(int64_t)> is_stop_or_eos;
    std::function<bool()>        cancel_check;
};

struct HsrRoundResult {
    bool     engaged          = false;
    bool     cancelled        = false;
    bool     snapshot_failed  = false;
    bool     restore_failed   = false;
    bool     verify_failed    = false;
    bool     early_flushed    = false;
    bool     nan_flushed      = false;
    bool     stopped_on_eos   = false;
    int      k1_star          = 0;
    int      k1_target        = 0;
    int      drafted_count    = 0;
    int      accepted_count   = 0;
    int      verify_chunks    = 0;
    int64_t  next_token       = -1;    // replacement or bonus token after accepted_tokens
    double   draft_ms         = 0.0;
    double   verify_ms        = 0.0;
    uint64_t round_seed       = 0ULL;
    std::array<int64_t, kMaxK1>     drafted_tokens{};
    std::array<float, kMaxK1>       drafted_probs{};
    std::array<uint64_t, kMaxK1 + 1> step_seeds{};
    std::array<int64_t, kMaxK1>     accepted_tokens{};
};

// Duck-typed Ops concept requirements (zero virtual dispatch overhead):
//   bool snapshot_gdp(int max_draft_m);
//   bool set_vram_only(bool on);
//   int64_t draft_step(int64_t in_tok, int32_t pos, float temp, uint64_t step_seed,
//                      int step_idx, float& out_prob, const float*& out_q, int& out_q_dim);
//   bool restore_gdp_and_rewind(int32_t pos_start);
//   bool verify_chunk(int64_t pending_tok, const int64_t* drafts, int chunk_k,
//                     float temp, uint64_t round_seed, const uint64_t* step_seeds,
//                     int step_offset, int& out_accepted, int64_t& out_next_tok);
//   double now_ms();
template <typename Ops>
inline HsrRoundResult run_hsr_macro_round(
    HsrDinkelbachController& ctrl,
    Ops& ops,
    const HsrRoundRequest& req)
{
    HsrRoundResult res{};
    if (!ctrl.config().enabled || !req.post_spill || req.max_verify_k < 1 || req.max_emit <= 1) {
        return res;
    }

    const int k1_star = ctrl.solve_optimal_k1(req.post_spill);
    res.k1_star = k1_star;
    if (k1_star < kMinK1) {
        return res;
    }

    int k1_eff = std::min(k1_star, kMaxK1);
    if (req.single_pass_only) {
        k1_eff = std::min(k1_eff, req.max_verify_k);
    }
    int max_draft_room = req.max_emit - 1;
    if (req.think_headroom >= 0) {
        max_draft_room = std::min(max_draft_room, req.think_headroom - 1);
    }
    k1_eff = std::min(k1_eff, max_draft_room);
    if (k1_eff < kMinK1) {
        return res;
    }
    res.k1_target = k1_eff;

    // 1. Pre-draw deterministic chunk-aligned per-step seeds S_0 .. S_{K_1^*} BEFORE drafting
    //    (exact mirror of verify_chunk's per-chunk seed + row mix -> 100% coupled DICE across all chunks).
    const uint64_t seed_in = req.rng_state ? *req.rng_state : 0x9E3779B97F4A7C15ULL;
    const uint64_t round_seed = splitmix64(seed_in);
    if (req.rng_state) *req.rng_state = round_seed;
    res.round_seed = round_seed;
    for (int j = 0; j <= k1_eff; ++j) {
        res.step_seeds[static_cast<size_t>(j)] =
            hsr_derive_step_seed_chunked(round_seed, j, req.max_verify_k);
    }

    // 2. Snapshot exact GDP3 SSM+conv state into idle d_shared_big_ tail (~36 us, fail-closed).
    if (!ops.snapshot_gdp(k1_eff + 1)) {
        res.snapshot_failed = true;
        return res;
    }

    // 3. RAII scope guard guaranteeing vram_only=false, APSC round close, AND GDP restore even on exception/cancel.
    struct HsrSessionGuard {
        Ops&    ops;
        int32_t pos_start;
        bool    vram_only_on = false;
        bool    restored     = false;
        bool    apsc_begun   = false;
        ~HsrSessionGuard() noexcept {
            if (vram_only_on) {
                (void)ops.set_vram_only(false);
                vram_only_on = false;
            }
            if (!restored) {
                (void)ops.restore_gdp_and_rewind(pos_start);
                restored = true;
            }
            if (apsc_begun) {
                if constexpr (requires { ops.on_apsc_end_round(); }) {
                    ops.on_apsc_end_round();
                }
                apsc_begun = false;
            }
        }
    } guard{ops, req.pos_start, false, false, false};

    if constexpr (requires { ops.on_apsc_begin_round(req.pos_start, k1_eff); }) {
        ops.on_apsc_begin_round(req.pos_start, k1_eff);
        guard.apsc_begun = true;
    }

    if (!ops.set_vram_only(true)) {
        guard.restored = true;
        (void)ops.restore_gdp_and_rewind(req.pos_start);
        res.snapshot_failed = true;
        return res;
    }
    guard.vram_only_on = true;

    // 4. Inner VRAM-only drafting loop with query-cosine drift early flush & stop/EOS cut.
    HsrQueryDriftMonitor drift_mon(req.drift_tau);
    const double t_draft_0 = ops.now_ms();
    int64_t draft_in = req.pending_token;
    int drafted = 0;

    for (int j = 0; j < k1_eff; ++j) {
        if (req.cancel_check && req.cancel_check()) {
            res.early_flushed = true;
            res.cancelled = true;
            break;
        }
        float out_prob = -1.0f;
        const float* out_q = nullptr;
        int out_q_dim = 0;
        const int64_t draft_tok = ops.draft_step(
            draft_in, req.pos_start + j, req.temperature,
            res.step_seeds[static_cast<size_t>(j)], j,
            out_prob, out_q, out_q_dim);

        if (out_q != nullptr && out_q_dim > 0) {
            if (j == 0) {
                if (!drift_mon.set_anchor(out_q, out_q_dim)) {
                    res.early_flushed = true;
                    res.nan_flushed = true;
                    break;
                }
            } else {
                const HsrDriftResult dr = drift_mon.check_step(out_q, out_q_dim);
                if (dr.flush) {
                    res.early_flushed = true;
                    res.nan_flushed = dr.nan_or_invalid;
                    break;
                }
            }
        }

        res.drafted_tokens[static_cast<size_t>(drafted)] = draft_tok;
        res.drafted_probs[static_cast<size_t>(drafted)] = out_prob;
        ++drafted;
        draft_in = draft_tok;

        // Wave-100 T2: APSC-HSR async 8L query streaming + proactive CPU needle miss early abort.
        if constexpr (requires { ops.on_apsc_draft_step(j); }) {
            if (ops.on_apsc_draft_step(j)) {
                res.early_flushed = true;
                break;
            }
        }

        if (req.is_stop_or_eos && req.is_stop_or_eos(draft_tok)) {
            res.stopped_on_eos = true;
            break;
        }
    }
    const double t_draft_1 = ops.now_ms();
    res.draft_ms = std::max(0.0, t_draft_1 - t_draft_0);
    res.drafted_count = drafted;

    if constexpr (requires { ops.on_apsc_flush_drafts(drafted, res.draft_ms); }) {
        ops.on_apsc_flush_drafts(drafted, res.draft_ms);
    }

    // 5. Disable VRAM-only mode & restore exact GDP snapshot + rewind cur_pos_ to pos_start.
    guard.vram_only_on = false;
    (void)ops.set_vram_only(false);
    guard.restored = true;
    if (!ops.restore_gdp_and_rewind(req.pos_start)) {
        res.restore_failed = true;
        return res;
    }

    if (res.cancelled) {
        return res;
    }

    // 6. Exact Full-1M..8M parallel verification (1 pass when drafted <= max_verify_k;
    //    strictly bounded chunks <= max_verify_k otherwise so zero OOB dispatch can occur).
    const double t_ver_0 = ops.now_ms();
    int offset = 0;
    int total_acc = 0;
    int verify_chunks = 0;
    int64_t cur_pending = req.pending_token;
    int64_t final_next = -1;

    while (true) {
        const int rem = drafted - offset;
        const int chunk_k = std::min(rem, req.max_verify_k);
        int chunk_acc = 0;
        int64_t chunk_next = -1;
        const int64_t* chunk_drafts = (chunk_k > 0)
            ? (res.drafted_tokens.data() + offset)
            : nullptr;
        const bool ok = ops.verify_chunk(
            cur_pending, chunk_drafts, chunk_k,
            req.temperature, round_seed, res.step_seeds.data(), offset,
            chunk_acc, chunk_next);
        if (!ok) {
            res.verify_failed = true;
            return res;
        }
        ++verify_chunks;
        chunk_acc = std::clamp(chunk_acc, 0, chunk_k);
        for (int i = 0; i < chunk_acc; ++i) {
            res.accepted_tokens[static_cast<size_t>(total_acc + i)] =
                res.drafted_tokens[static_cast<size_t>(offset + i)];
        }
        total_acc += chunk_acc;

        if (chunk_acc < chunk_k) {
            final_next = chunk_next;
            break;
        }
        offset += chunk_k;
        if (offset >= drafted) {
            final_next = chunk_next;
            break;
        }
        // Full chunk matched and offset < drafted: chunk_next is exact target prediction for
        // drafted_tokens[offset]. Compare directly without extra dispatch if mismatch.
        if (chunk_next != res.drafted_tokens[static_cast<size_t>(offset)]) {
            final_next = chunk_next;
            break;
        }
        res.accepted_tokens[static_cast<size_t>(total_acc)] =
            res.drafted_tokens[static_cast<size_t>(offset)];
        ++total_acc;
        cur_pending = res.drafted_tokens[static_cast<size_t>(offset)];
        ++offset;
        // If offset == drafted after accepting chunk_next, next loop runs chunk_k == 0 for bonus.
    }

    const double t_ver_1 = ops.now_ms();
    res.verify_ms = std::max(0.0, t_ver_1 - t_ver_0);
    res.verify_chunks = verify_chunks;
    res.accepted_count = total_acc;
    res.next_token = final_next;
    res.engaged = true;

    // 7. Update online Dinkelbach EMAs & telemetry counters.
    const auto& cfg = ctrl.config();
    const double per_chunk_ver_ms = (verify_chunks > 0)
        ? (res.verify_ms / static_cast<double>(verify_chunks))
        : 0.0;
    const double avg_chunk_m = (verify_chunks > 0)
        ? (static_cast<double>(drafted + verify_chunks) / static_cast<double>(verify_chunks))
        : 1.0;
    const double t_scan_obs = (verify_chunks > 0 && std::isfinite(per_chunk_ver_ms))
        ? std::max(0.0, per_chunk_ver_ms - cfg.t_verify_base_ms -
                            avg_chunk_m * ctrl.t_verify_per_tok_ema_ms())
        : -1.0;
    const double t_fast_obs = (drafted > 0 && res.draft_ms > 0.0)
        ? (res.draft_ms / static_cast<double>(drafted))
        : -1.0;

    ctrl.observe_round(
        drafted, total_acc, res.early_flushed, res.nan_flushed,
        t_scan_obs, t_fast_obs, /*t_verify_per_tok_ms=*/-1.0);
    return res;
}

} // namespace hf::nemochonk::hsr
