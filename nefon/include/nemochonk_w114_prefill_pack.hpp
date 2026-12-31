#pragma once

// ============================================================================
// Wave-114 Track C: Prefill (chunk, SB) arena pack planner + B=4 SpecDepth sweep.
//
// Pure C++20 header (zero CUDA/HIP dependency) so nemochonk_engine.cu and the
// ASan+UBSan CPU test share the exact production byte math.
//
// Scope:
//   1. Exact Step-5 (prefill activation/GEMM scratch) arena footprint as a
//      function of (chunk = MS, super-batch = M_wide) for Core v7.5-S. Mirrors
//      NemoChonkEngine::init_impl Step 5 line for line (estimate_step5_bytes
//      lambda + every arena_.alloc_typed between d_streams_ and d_sample_out_).
//      Validated against the live W113 silicon line
//        "prefill scratch: prefill_chunk=1024 moe_super_batch=2048 M_wide=2048 |
//         wide=66.16 MiB shared_big=56.00 MiB scratch_bf16=92.50 MiB
//         exl3_ws=148.50 MiB step5_total=264.66 MiB"  [M] d89a409 /tmp/megaslot_4481_w113_prod.log:76
//   2. Legacy static reserve_for_step5 table (nemochonk_engine.cu hot-tier
//      arming) vs the exact pack-aware reserve.
//   3. NEFON_PREFILL_2048_PACK=1 planner: moves the (chunk, SB)-scaled
//      activation I/O buffers {d_streams_hi/lo, d_mixed, d_sc_in, d_ffn_in,
//      d_sublayer_y, d_moe_in, d_moe_out} into ONE outside-arena cudaMalloc
//      "pack" when (and only when) the requested pair does not fit in-arena,
//      preserving 14,848/14,848 resident experts and hot_tokens.
//   4. B=4 SpecDepth: expected Base-route probability under the unanimous-easy
//      gate (q^B) vs a hypothetical per-row mask, for h_easy A/B sweeps.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace hf::nemochonk::w114 {

inline constexpr size_t kMiB = 1024ULL * 1024ULL;
inline constexpr double  kMiBf = 1048576.0;

[[nodiscard]] constexpr size_t align_up(size_t n, size_t a) noexcept {
    return (a == 0) ? n : ((n + a - 1) / a) * a;
}

// ---------------------------------------------------------------------------
// 1. Step-5 dims (Core v7.5-S defaults == live W113 d89a409 B=4 rocket).
// ---------------------------------------------------------------------------
struct Step5Dims {
    int H                = 3072;    // cfg_.dim
    int hidden_dim       = 12288;   // cfg_.hidden_dim
    int gdp_vo_dim       = 1536;    // V_H * DV = 24 * 64
    int gdp_c_dim        = 16896;   // gdp_q_dim + gdp_k_dim + gdp_v_dim = 3072 + 9216 + 4608
    int dsa_q_dim        = 4096;    // cfg_.q_dim() = n_heads * head_dim = 16 * 256
    int dsa_kv_dim       = 256;     // cfg_.kv_dim() = n_kv_heads * head_dim
    int V_H              = 24;      // cfg_.gdp_n_v_heads
    int R_HH             = 3;       // cfg_.gdp_num_householder
    int sh_ff            = 4096;    // moe_num_shared_experts * moe_expert_hidden_dim
    int max_moe_e        = 512;     // max(cfg_.max_moe_num_experts(), mtp_.num_experts)
    int max_idx_h        = 4;       // max(cfg_.dsa_n_heads, cfg_.mtp_dsa_n_heads)
    int max_idx_d        = 128;     // max(cfg_.dsa_head_dim, cfg_.mtp_dsa_head_dim)
    int max_idx_k        = 2048;    // max(cfg_.dsa_topk, cfg_.mtp_dsa_topk)
    int residual_dim     = 9216;    // cfg_.residual_dim() = num_residuals * dim
    int moe_latent_dim   = 768;
    int moe_top_k        = 10;
    int vocab_size       = 147456;
    int max_moe_ff       = 4096;    // cfg_.max_moe_expert_hidden_dim()
    int verify_buf_rows  = 8;
    int argmax_stage1_chunks = 64;  // nemochonk_engine.cu ARGMAX_STAGE1_CHUNKS
    bool mtp_loaded      = true;
    bool wide_res_fp24   = true;    // NEFON_WIDE_RES_FP24=1 && !tok_emb_wide_
    bool has_exl3        = true;    // has_exl3_backbone_ || w_output_.is_exl3
    bool compact_qkv_2b  = true;    // gdp_qkv_fp16_compact (W92-P1)
    bool shexp_hoist     = true;    // NEFON_SHEXP_HOIST default 1
    size_t idx_score_alloc_floats = 4194304ULL; // stream_index ON, FP32 scores, B_K=65536, M_Q=64 -> 16 MiB
    size_t dag_b         = 0;       // moe_shexp_parallel_dag_ = 0 in the rocket
};

// Exact byte breakdown of ONE Step-5 allocation set. Every field mirrors one
// arena_.alloc_typed in nemochonk_engine.cu init_impl Step 5.
struct Step5Bytes {
    // --- pre-buf (what the "prefill scratch:" log line reports as step5_total) ---
    size_t streams_hi      = 0;  // "streams_fp24_hi"  M_wide * residual_dim * 2
    size_t streams_lo      = 0;  // "streams_fp24_lo"  M_wide * residual_dim * 1
    size_t mixed           = 0;  // "mixed"       MS * H * 4
    size_t sc_in           = 0;  // "sc_in"       MS * H * 4
    size_t ffn_in          = 0;  // "ffn_in"      MS * H * 4
    size_t sublayer_y      = 0;  // "sublayer_y"  MS * H * 4
    size_t moe_in          = 0;  // "moe_in"      M_wide * moe_latent_dim * 4
    size_t moe_out         = 0;  // "moe_out"     M_wide * moe_latent_dim * 4
    size_t router_logits   = 0;  // "router_logits" MS * max_moe_e * 4
    size_t topk_ids_w      = 0;  // "topk_ids" + "topk_weights"
    size_t shared_big      = 0;  // "shared_qkv_ffn_dsa"  (+ optional shexp_hoist sb_extra)
    size_t scratch_bf16    = 0;  // "scratch_bf16"
    size_t sb_extra        = 0;  // part of shared_big that exceeds the base max(qkv,ffn,shexp,mtp,dsa) footprint
    // --- post-buf (allocated after the log line) ---
    size_t buf_gdp_dsa_idx = 0;  // buf_zgate..buf_gdp_out, dsa_k/v, idx_q/k/w/w_scaled, idx_counts
    size_t pf_tok_ids      = 0;
    size_t logits_argmax_misc = 0; // logits, argmax_scratch, argmax_stage_*, argmax, draft_pairs, dsa_ctrl, sample_*
    size_t b3_mtp_seed      = 0;  // 0 (mtp_trunk_seeded OFF in the rocket)

    [[nodiscard]] constexpr size_t pre_buf_total() const noexcept {
        return streams_hi + streams_lo + mixed + sc_in + ffn_in + sublayer_y +
               moe_in + moe_out + router_logits + topk_ids_w + shared_big + scratch_bf16;
    }
    [[nodiscard]] constexpr size_t real_total() const noexcept {
        return pre_buf_total() + buf_gdp_dsa_idx + pf_tok_ids + logits_argmax_misc + b3_mtp_seed;
    }
    // NEFON_PREFILL_2048_PACK=1 relocates exactly these (activation I/O, never a workspace).
    [[nodiscard]] constexpr size_t pack_bytes() const noexcept {
        return streams_hi + streams_lo + mixed + sc_in + ffn_in + sublayer_y + moe_in + moe_out;
    }
    [[nodiscard]] constexpr size_t in_arena_total() const noexcept {
        return real_total() - pack_bytes();
    }
};

// Mirrors the Step-5 `estimate_step5_bytes` lambda (the W100 planner's view, +16 MiB margin, no post-buf).
[[nodiscard]] inline size_t estimate_step5_bytes(int ms, int mw, const Step5Dims& d) noexcept {
    const size_t stream_b = d.wide_res_fp24
        ? size_t(mw) * size_t(d.residual_dim) * 3ULL
        : size_t(mw) * size_t(d.residual_dim) * 4ULL;
    const size_t wide_b = stream_b +
        size_t(mw) * (2ULL * size_t(d.moe_latent_dim) + 2ULL * size_t(d.moe_top_k) + 1ULL) * 4ULL;
    const size_t chunk_b =
        size_t(ms) * (4ULL * size_t(d.H) + size_t(std::max(1, d.max_moe_e)) +
                      2ULL * size_t(d.gdp_vo_dim) + 2ULL * size_t(d.V_H) +
                      2ULL * size_t(d.V_H * d.R_HH) + 2ULL * size_t(d.dsa_kv_dim) +
                      size_t(d.max_idx_h * d.max_idx_d + d.max_idx_d + 2 * d.max_idx_h + 1)) * 4ULL;
    const size_t qkv_e = d.compact_qkv_2b
        ? ((size_t(ms) * size_t(d.gdp_c_dim) + 1ULL) / 2ULL)
        : (size_t(ms) * size_t(d.gdp_c_dim));
    const size_t ffn_e   = size_t(ms) * size_t(d.hidden_dim);
    const size_t shexp_e = size_t(ms) * size_t(d.sh_ff);
    const size_t mtp_e   = d.mtp_loaded ? (size_t(ms) * size_t(2 * d.H)) : 0ULL;
    const size_t dsa_a_e = align_up(size_t(ms) * size_t(d.dsa_q_dim), 64) +
                           align_up(size_t(ms) * size_t(d.dsa_q_dim), 64) +
                           align_up(size_t(ms) * size_t(std::max(1, d.max_idx_k)), 64);
    const size_t idx_floats = d.idx_score_alloc_floats;
    // need_gdp_qkv_tmp == false (all-EXL3 backbone in the rocket) -> lifetime-disjoint max().
    const size_t big_e = std::max({qkv_e, ffn_e, shexp_e, mtp_e, dsa_a_e + idx_floats});
    const size_t big_b = big_e * 4ULL;
    const int mk_lin = std::max({d.H, d.hidden_dim, d.gdp_vo_dim, d.dsa_q_dim, 2 * d.H});
    const int mn_lin = std::max({d.vocab_size, d.hidden_dim, d.gdp_c_dim, d.dsa_q_dim, d.max_moe_e});
    const size_t wt_e   = std::min<size_t>(8ULL << 20, size_t(mn_lin) * size_t(mk_lin));
    const size_t gemm_sc = size_t(ms) * size_t(mk_lin) + wt_e;
    const size_t moe_sc  = size_t(d.max_moe_ff) * size_t(d.moe_latent_dim) +
                           size_t(ms) * (size_t(d.max_moe_ff) + 2ULL * size_t(d.moe_latent_dim));
    size_t sc_elems = std::max(gemm_sc, moe_sc);
    if (d.has_exl3) {
        const size_t lm_tmp      = size_t(d.verify_buf_rows) * size_t(d.vocab_size) * 4ULL;
        const size_t exl3_ws_b   = (64ULL << 20) + size_t(ms) * size_t(mk_lin) * 2ULL + lm_tmp + 4096ULL;
        sc_elems = std::max(sc_elems, size_t{(exl3_ws_b + 1ULL) / 2ULL});
    }
    const size_t sc_b  = sc_elems * 2ULL;
    return wide_b + chunk_b + big_b + sc_b + d.dag_b + (16ULL << 20);
}

// Exact REAL arena bytes of Step 5 (every alloc_typed). `arena_free_before_step5`
// feeds the shexp_hoist `sb_extra` decision exactly as the engine does; pass
// the in-arena free bytes (arena_.capacity() - arena_.used()) at Step-5 entry.
[[nodiscard]] inline Step5Bytes real_step5_bytes(
    int ms, int mw, const Step5Dims& d, size_t arena_free_before_step5,
    size_t min_moe_headroom = 0ULL) noexcept
{
    Step5Bytes b{};
    if (ms <= 0 || mw <= 0) return b;
    const size_t stream_elems = size_t(mw) * size_t(d.residual_dim);
    if (d.wide_res_fp24) {
        b.streams_hi = stream_elems * 2ULL;
        b.streams_lo = stream_elems * 1ULL;
    } else {
        b.streams_hi = stream_elems * 4ULL;  // "streams" FP32 lives in the hi slot for accounting
        b.streams_lo = 0;
    }
    const size_t fp24_saved_bytes = d.wide_res_fp24 ? stream_elems : 0ULL;

    b.mixed      = size_t(ms) * size_t(d.H) * 4ULL;
    b.sc_in      = size_t(ms) * size_t(d.H) * 4ULL;
    b.ffn_in     = size_t(ms) * size_t(d.H) * 4ULL;
    b.sublayer_y = size_t(ms) * size_t(d.H) * 4ULL;
    b.moe_in     = size_t(mw) * size_t(d.moe_latent_dim) * 4ULL;
    b.moe_out    = size_t(mw) * size_t(d.moe_latent_dim) * 4ULL;
    b.router_logits = size_t(ms) * size_t(std::max(1, d.max_moe_e)) * 4ULL;
    b.topk_ids_w    = size_t(mw) * size_t(d.moe_top_k) * 4ULL + size_t(mw) * size_t(d.moe_top_k) * 4ULL;

    // shared_big
    const size_t qkv_buf_elems_fp32 = size_t(ms) * size_t(d.gdp_c_dim);
    const size_t qkv_buf_elems = d.compact_qkv_2b ? ((qkv_buf_elems_fp32 + 1) / 2) : qkv_buf_elems_fp32;
    const size_t ffn_inter_elems   = size_t(ms) * size_t(d.hidden_dim);
    const size_t mtp_cat_need      = d.mtp_loaded ? size_t(ms) * size_t(2 * d.H) : 0ULL;
    const size_t shexp_need        = size_t(ms) * size_t(d.sh_ff);
    const size_t dsa_q_elems       = size_t(ms) * size_t(d.dsa_q_dim);
    const size_t idx_topk_elems    = size_t(ms) * size_t(std::max(1, d.max_idx_k));
    const size_t dsa_alias_need    = align_up(dsa_q_elems, 64) + align_up(dsa_q_elems, 64) + align_up(idx_topk_elems, 64);
    const size_t dsa_total         = dsa_alias_need + d.idx_score_alloc_floats;
    size_t shared_big_elems = std::max({qkv_buf_elems, ffn_inter_elems, shexp_need, mtp_cat_need, dsa_total});
    const size_t base_sb_bytes = shared_big_elems * 4ULL;
    b.sb_extra = 0;
    if (d.wide_res_fp24 && d.shexp_hoist && mw > ms) {
        const size_t wide_h_bytes  = align_up(size_t(mw) * size_t(d.H) * 4ULL, 256);
        const size_t wide_sh_bytes = align_up(size_t(mw) * size_t(d.sh_ff) * 4ULL, 256);
        const size_t x_rot_bytes   = align_up(size_t(mw) * size_t(d.H) * 2ULL, 256);
        const size_t need_tight_b  = x_rot_bytes + std::max(wide_h_bytes, wide_sh_bytes);
        if (need_tight_b > base_sb_bytes) {
            const size_t want_extra = need_tight_b - base_sb_bytes;
            // Engine: want_extra <= fp24_saved_bytes && estimate + want_extra + headroom <= arena_free_before_step5
            //         && want_extra + headroom <= cur_free(== arena_free_before_step5 at this point).
            if (want_extra <= fp24_saved_bytes &&
                estimate_step5_bytes(ms, mw, d) + want_extra + min_moe_headroom <= arena_free_before_step5 &&
                want_extra + min_moe_headroom <= arena_free_before_step5) {
                shared_big_elems = (need_tight_b + 3ULL) / 4ULL;
                b.sb_extra = shared_big_elems * 4ULL - base_sb_bytes;
            }
        }
    }
    b.shared_big = shared_big_elems * 4ULL;

    // scratch_bf16
    const int max_k_lin = std::max({d.H, d.hidden_dim, d.gdp_vo_dim, d.dsa_q_dim, 2 * d.H});
    const int max_n_lin = std::max({d.vocab_size, d.hidden_dim, d.gdp_c_dim, d.dsa_q_dim, d.max_moe_e});
    const size_t w_tile_elems = std::min<size_t>(8ULL << 20, size_t(max_n_lin) * size_t(max_k_lin));
    const size_t gemm_scratch = size_t(ms) * size_t(max_k_lin) + w_tile_elems;
    const size_t moe_scratch  = size_t(d.max_moe_ff) * size_t(d.moe_latent_dim) +
                                size_t(ms) * (size_t(d.max_moe_ff) + 2ULL * size_t(d.moe_latent_dim));
    size_t scratch_elems = std::max(gemm_scratch, moe_scratch);
    if (d.has_exl3) {
        const size_t lm_head_tmp   = size_t(d.verify_buf_rows) * size_t(d.vocab_size) * 4ULL;
        const size_t exl3_ws_bytes = (64ULL << 20) + size_t(ms) * size_t(max_k_lin) * 2ULL + lm_head_tmp + 4096ULL;
        scratch_elems = std::max(scratch_elems, size_t{(exl3_ws_bytes + 1ULL) / 2ULL});
    }
    b.scratch_bf16 = scratch_elems * 2ULL;

    // post-buf
    const size_t per_row_floats =
        size_t(d.gdp_vo_dim) + size_t(d.V_H) + size_t(d.V_H * d.R_HH) + size_t(d.V_H) +
        size_t(d.V_H * d.R_HH) + size_t(d.gdp_vo_dim) +
        size_t(d.dsa_kv_dim) + size_t(d.dsa_kv_dim) +
        size_t(d.max_idx_h * d.max_idx_d) + size_t(d.max_idx_d) +
        size_t(d.max_idx_h) + size_t(d.max_idx_h);
    b.buf_gdp_dsa_idx = size_t(ms) * per_row_floats * 4ULL + size_t(ms) * 4ULL; // idx_counts int32
    b.pf_tok_ids = size_t(std::max(1, mw)) * 4ULL;
    const int v_buf_k = std::max(1, d.verify_buf_rows - 1);
    const size_t argmax_sc_bytes = size_t((d.vocab_size + 3) / 4) * 3ULL * 4ULL;
    b.logits_argmax_misc =
        size_t(d.verify_buf_rows) * size_t(d.vocab_size) * 4ULL +   // logits
        ((argmax_sc_bytes + 3ULL) / 4ULL) * 4ULL +                  // argmax_scratch
        size_t(d.verify_buf_rows) * size_t(d.argmax_stage1_chunks) * 4ULL +
        size_t(d.verify_buf_rows) * size_t(d.argmax_stage1_chunks) * 4ULL +
        size_t(d.verify_buf_rows) * 4ULL +                           // argmax
        size_t(2 * v_buf_k) * 4ULL +                                 // draft_pairs
        size_t(d.verify_buf_rows + 1) * 4ULL +                       // dsa_ctrl
        size_t(v_buf_k) * 4ULL +                                     // sample_draft_ids
        size_t(d.verify_buf_rows) * 16ULL;                           // sample_out
    b.b3_mtp_seed = 0;
    return b;
}

// ---------------------------------------------------------------------------
// 2. Legacy static reserve_for_step5 table (nemochonk_engine.cu hot-tier arming).
// ---------------------------------------------------------------------------
[[nodiscard]] inline size_t legacy_reserve_for_step5(
    int max_chunk, int eff_m_wide, bool want_wr_fp24, bool bk_compact_64k,
    size_t wide_extra_bytes = 0ULL) noexcept
{
    if (want_wr_fp24 && max_chunk <= 1024 && eff_m_wide <= 2048) {
        return bk_compact_64k ? (280ULL << 20) : (328ULL << 20);
    }
    if (want_wr_fp24 && max_chunk <= 1024 && eff_m_wide <= 4096 && bk_compact_64k) {
        return 340ULL << 20;
    }
    if (want_wr_fp24 && max_chunk <= 1024) {
        return (430ULL << 20) + wide_extra_bytes;
    }
    if (want_wr_fp24 && max_chunk <= 2048) {
        return (512ULL << 20) + wide_extra_bytes;
    }
    return 920ULL << 20;
}

// Exact pack-aware reserve: max(planner estimate minus the relocated pack estimate, REAL in-arena bytes).
// The real floor matters because the shexp_hoist `sb_extra` (+32 MiB at chunk=1024/M_wide=4096) is
// added AFTER estimate_step5_bytes runs, so the legacy planner can under-reserve by ~21 MiB there.
[[nodiscard]] inline size_t exact_reserve_for_step5(
    int max_chunk, int eff_m_wide, const Step5Dims& d, bool pack_engaged,
    size_t arena_free_for_sb_extra = static_cast<size_t>(-1)) noexcept
{
    size_t r = estimate_step5_bytes(max_chunk, eff_m_wide, d);
    if (pack_engaged) {
        // Estimate-view of the pack: wide_b(streams+moe) + the 4H term of chunk_b.
        const size_t stream_b = d.wide_res_fp24
            ? size_t(eff_m_wide) * size_t(d.residual_dim) * 3ULL
            : size_t(eff_m_wide) * size_t(d.residual_dim) * 4ULL;
        const size_t pack_est = stream_b +
            size_t(eff_m_wide) * (2ULL * size_t(d.moe_latent_dim) + 2ULL * size_t(d.moe_top_k) + 1ULL) * 4ULL +
            size_t(max_chunk) * 4ULL * size_t(d.H) * 4ULL;
        r = (r > pack_est) ? r - pack_est : 0ULL;
    }
    const Step5Bytes rb = real_step5_bytes(max_chunk, eff_m_wide, d, arena_free_for_sb_extra, 0ULL);
    const size_t real_in = pack_engaged ? rb.in_arena_total() : rb.real_total();
    return std::max(r, real_in);
}

// post_batch_arena_slack == arena_free_now - hot_idx - expert_reserve - step5_reserve - dig_delta.
[[nodiscard]] constexpr size_t post_batch_arena_slack_bytes(
    size_t arena_free_now, size_t hot_idx_total, size_t expert_reserve,
    size_t step5_reserve, size_t post_hot_dig_delta) noexcept
{
    const size_t used = hot_idx_total + expert_reserve + step5_reserve + post_hot_dig_delta;
    return (arena_free_now > used) ? arena_free_now - used : 0ULL;
}

// ---------------------------------------------------------------------------
// 3. NEFON_PREFILL_2048_PACK planner.
// ---------------------------------------------------------------------------

// Candidate (chunk, SB) pairs in the engine's W100 planner step-down order for a
// requested (2048, 4096) or (1024, 4096): chunk 2048 -> SB 8192,6144,4096; then chunk 1024 -> ...
[[nodiscard]] inline std::vector<std::pair<int, int>> candidate_pairs(int req_chunk, int req_sb) noexcept {
    std::vector<std::pair<int, int>> out;
    int chunk = req_chunk;
    while (chunk >= 512) {
        int cand = std::max(req_sb, 8192);
        cand = (cand / chunk) * chunk;
        while (cand >= 2 * chunk) {
            out.emplace_back(chunk, cand);
            int next = (cand > 8192) ? 8192 : (cand > 6144) ? 6144 : (cand > 4096) ? 4096 : (cand > 2048) ? 2048 : (cand > 1024) ? 1024 : 0;
            if (next >= chunk) next = (next / chunk) * chunk;
            if (next >= cand) next = cand - chunk;
            if (next <= 0) break;
            cand = next;
        }
        chunk = (chunk > 2048) ? 2048 : (chunk > 1024) ? 1024 : (chunk > 512) ? 512 : 0;
        if (chunk == 0) break;
    }
    return out;
}

struct PackPlan {
    bool   ok                 = false;
    int    chunk              = 0;
    int    sb                 = 0;      // M_wide when >= 2*chunk, else 0
    int    m_wide             = 0;
    bool   pack_engaged       = false;
    size_t pack_bytes         = 0;      // real bytes relocated outside the arena
    size_t in_arena_real      = 0;      // real Step-5 bytes left inside the arena
    size_t in_arena_estimate  = 0;      // planner-view bytes (>= in_arena_real - post-buf)
    bool   stepped_down       = false;
};

struct PackPlanInput {
    int    req_chunk          = 2048;
    int    req_sb             = 4096;
    bool   pack_flag          = false;  // NEFON_PREFILL_2048_PACK
    size_t step5_budget_bytes = 0;      // arena_free_before_step5 - expert_reserve_step5 (min_moe_headroom = 0 when reserve > 0)
    size_t arena_free_before_step5 = static_cast<size_t>(-1); // real arena free at Step-5 entry (feeds the shexp_hoist sb_extra gate; ~20 GiB live so it always passes)
    size_t external_free      = 0;      // cudaMemGetInfo free at Step 5
    size_t min_free_after_pack = 1150ULL * kMiB; // NEFON_PREFILL_2048_PACK_MIN_FREE_MIB
    size_t min_moe_headroom   = 0;
    Step5Dims dims{};
};

// Decides the highest (chunk, SB) whose IN-ARENA Step-5 estimate fits `step5_budget_bytes`.
// Without the flag this reproduces the W100 planner's choice exactly. With the flag,
// the pack is engaged only when the requested pair does NOT fit in-arena and the
// outside-arena cudaMalloc leaves >= min_free_after_pack bytes free. A pair that fits
// in-arena without the pack never takes it (zero-change invariant).
[[nodiscard]] inline PackPlan plan_prefill_pack(const PackPlanInput& in) noexcept {
    PackPlan out{};
    const auto pairs = candidate_pairs(in.req_chunk, in.req_sb);
    if (pairs.empty()) return out;

    auto plan_no_pack = [&](PackPlan& o) {
        for (const auto& [c, s] : pairs) {
            const size_t est = estimate_step5_bytes(c, s, in.dims);
            if (est + in.min_moe_headroom <= in.step5_budget_bytes) {
                o.ok = true; o.chunk = c; o.sb = s; o.m_wide = s; o.pack_engaged = false; o.pack_bytes = 0;
                o.in_arena_estimate = est;
                o.in_arena_real = real_step5_bytes(c, s, in.dims, in.arena_free_before_step5, in.min_moe_headroom).real_total();
                o.stepped_down = (c != in.req_chunk) || (s != in.req_sb);
                return true;
            }
        }
        return false;
    };

    if (!in.pack_flag) { (void)plan_no_pack(out); return out; }

    // Flag ON: only engage when the requested pair itself does not fit in-arena.
    const size_t req_est = estimate_step5_bytes(in.req_chunk, in.req_sb, in.dims) + in.min_moe_headroom;
    if (req_est <= in.step5_budget_bytes) { (void)plan_no_pack(out); return out; }

    for (const auto& [c, s] : pairs) {
        // Zero-change invariant: a pair that already fits in-arena never takes the pack.
        if (estimate_step5_bytes(c, s, in.dims) + in.min_moe_headroom <= in.step5_budget_bytes) {
            out.ok = true; out.chunk = c; out.sb = s; out.m_wide = s; out.pack_engaged = false; out.pack_bytes = 0;
            out.in_arena_estimate = estimate_step5_bytes(c, s, in.dims);
            out.in_arena_real = real_step5_bytes(c, s, in.dims, in.arena_free_before_step5, in.min_moe_headroom).real_total();
            out.stepped_down = (c != in.req_chunk) || (s != in.req_sb);
            return out;
        }
        const Step5Bytes rb = real_step5_bytes(c, s, in.dims, in.arena_free_before_step5, in.min_moe_headroom);
        const size_t pack = rb.pack_bytes();
        const size_t est_in = exact_reserve_for_step5(c, s, in.dims, /*pack_engaged=*/true,
                                                      in.arena_free_before_step5) + in.min_moe_headroom;
        if (est_in > in.step5_budget_bytes) continue;
        if (pack == 0) continue;  // nothing to relocate for this pair
        if (in.external_free < pack + in.min_free_after_pack) continue;  // cannot relocate safely
        out.ok = true; out.chunk = c; out.sb = s; out.m_wide = s; out.pack_engaged = true; out.pack_bytes = pack;
        out.in_arena_estimate = est_in;
        out.in_arena_real = rb.in_arena_total();
        out.stepped_down = (c != in.req_chunk) || (s != in.req_sb);
        return out;
    }
    // Nothing fits even with the pack: legacy planner decides (fail-closed step-down).
    (void)plan_no_pack(out);
    return out;
}

// ---------------------------------------------------------------------------
// 4. B=4 SpecDepth: unanimous-easy gate probability + per-row mask bound.
// ---------------------------------------------------------------------------
//
// resolve_b4_specdepth_step() (nemochonk_w111_b4_turbo.hpp) routes a B=4 verify
// step to the Base 1x1 graph only when EVERY active non-persistent row has
// -ln p0 <= h_easy. With independent per-row easy probability q this is q^B.
// A per-row mask would route each row independently: E[#Base rows] = B*q, but
// the V4 pair kernels are interleaved with the 36-pair main forward, so the
// step still launches every pair for the hard rows -> the step-level saving is
// bounded by the fraction of steps with ZERO hard rows (= q^B), not B*q.
[[nodiscard]] inline double b4_unanimous_base_route_prob(double q, int B) noexcept {
    if (B <= 0 || q <= 0.0) return 0.0;
    if (q >= 1.0) return 1.0;
    return std::pow(q, static_cast<double>(B));
}

// P(at least one hard row) == 1 - q^B: share of steps that still run full V4.
[[nodiscard]] inline double b4_any_hard_step_prob(double q, int B) noexcept {
    return 1.0 - b4_unanimous_base_route_prob(q, B);
}

struct HEasySweepRow {
    float  h_easy      = 0.0f;
    double q_easy      = 0.0;   // P(-ln p0 <= h_easy) under the fitted model
    double base_route  = 0.0;   // q^B
    double v4_steps    = 0.0;   // 1 - q^B
};

// Piecewise-linear calibration of q(h_easy) from [M] anchor points of the
// draft-prob entropy distribution (operator-supplied). Anchors MUST come from
// measured b4_specdepth_steps_base/v4 ratios; defaults in the test are synthetic.
[[nodiscard]] inline std::vector<HEasySweepRow> b4_h_easy_sweep(
    int B, const std::vector<float>& h_anchor, const std::vector<double>& q_anchor,
    const std::vector<float>& h_grid) noexcept
{
    std::vector<HEasySweepRow> out;
    if (h_anchor.empty() || q_anchor.empty() || h_anchor.size() != q_anchor.size()) return out;
    for (float h : h_grid) {
        double q = q_anchor.front();
        for (size_t i = 0; i + 1 < h_anchor.size(); ++i) {
            const double h0 = h_anchor[i], h1 = h_anchor[i + 1];
            if (h >= h0 && h <= h1 && h1 > h0) {
                const double t = (h - h0) / (h1 - h0);
                q = q_anchor[i] + t * (q_anchor[i + 1] - q_anchor[i]);
                break;
            }
            if (h > h1) q = q_anchor[i + 1];
        }
        HEasySweepRow r{};
        r.h_easy     = h;
        r.q_easy     = q;
        r.base_route = b4_unanimous_base_route_prob(q, B);
        r.v4_steps   = 1.0 - r.base_route;
        out.push_back(r);
    }
    return out;
}

} // namespace hf::nemochonk::w114
