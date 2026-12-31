// Wave-99 W99-Carbon-2 Brutal Audit Regression Test (0% GPU; ASan/UBSan/TSan clean):
// Verifies ALL 7 W99-Carbon-2 P0/P1 fixes + P2-1 hardening:
//   [P0-1] TKM-MTP save_session/load_session nullptr guard & h_mtp_kv_pageable_ roundtrip contract
//   [P0-2] DualCcdVcacheCoIndexer strict seq_cst Dekker prefetch-abort handshake (TSan race-free!)
//   [P0-3] HSR & AK5 V4 m=2 GDP3 banks (+7.55 MiB -> 37.74 MiB total) slice bounds & 0-ULP ring rollback
//   [P0-4] HSR fast-drafting guards (save_prefix_boundaries, ak5_maybe_capture_snapshot, SA-HCB/anchor,
//          and Ak5Gdp3SnapshotRing::invalidate_after preserving historical pre-HSR checkpoints)
//   [P1-1] Pro VII load_session reset + Native-8M HugePagePinnedPool hoisted decode + graph capture gates
//   [P1-2] HSR multi-chunk coupled DICE seed parity (exact GPU sampler_hash_gumbel key identity + 0 reuse)
//   [P1-3] TKM-MTP 4 missed (d_mtp_idx_k_cache_ || tkm_mtp_active()) populate gates
//   [P2-1] RqBalsa18 multi-chunk chunk_rows % 8 == 0 alignment guard

#include "nemochonk_ak5_gdp3_ring.hpp"
#include "nemochonk_dualccd_vcache_coindex.hpp"
#include "nemochonk_hsr_controller.hpp"
#include "nemochonk_hsr_outer_loop.hpp"
#include "nemochonk_rqbalsa18_inplace.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Exact CPU mirror of GPU sampler_hash_u01 / sampler_hash_gumbel in nemochonk_kernels.cu:36842-36860.
uint64_t gpu_sampler_hash_key(uint64_t seed, int m, uint32_t tag) noexcept {
    return seed ^
           (static_cast<uint64_t>(m + 1) * hf::nemochonk::hsr::kHsrSamplerRowMix) ^
           (static_cast<uint64_t>(tag) * 0x94d049bb133111ebULL);
}

float gpu_sampler_hash_gumbel(uint64_t seed, int m, uint32_t v) noexcept {
    const uint64_t h = hf::nemochonk::hsr::splitmix64(gpu_sampler_hash_key(seed, m, v));
    float u = (static_cast<float>(static_cast<uint32_t>(h)) + 0.5f) * 2.3283064365386963e-10f;
    if (u > 0.99999994f) u = 0.99999994f;
    const float e = (u < 1e-4f)
        ? (u + 0.5f * u * u)
        : ((u < 0.5f) ? (-std::log1p(-u)) : (-std::log(1.0f - u)));
    return -std::log(e);
}

int32_t gpu_gumbel_sample_row(const float* logits, int V, float temp, uint64_t seed, int m) noexcept {
    const float inv_t = 1.0f / temp;
    float best_g = -std::numeric_limits<float>::infinity();
    int32_t best_v = -1;
    for (int v = 0; v < V; ++v) {
        const float g = logits[v] * inv_t + gpu_sampler_hash_gumbel(seed, m, static_cast<uint32_t>(v));
        if (best_v < 0 || g > best_g || (g == best_g && v < best_v)) {
            best_g = g;
            best_v = v;
        }
    }
    return best_v;
}

// ---------------------------------------------------------------------------
// 1. [P0-3] HSR + AK5 V4 m=2 GDP3 Banks (+7.55 MiB -> 37.74 MiB)
// ---------------------------------------------------------------------------
void test_p0_3_v4_hsr_and_ak5() {
    namespace hsr = hf::nemochonk::hsr;
    namespace ak5 = hf::nemochonk::ak5;

    const size_t sb_144 = 144ULL << 20;
    const size_t alias_80 = 80ULL << 20;

    // 37.734 MiB Base+V4 fits cleanly inside 144 MiB d_shared_big_ tail above 80 MiB alias.
    const auto pv4 = hsr::plan_shared_big_gdp_snapshot_slice(
        sb_144, alias_80,
        hsr::kCoreV75sSsmBytes, hsr::kCoreV75sConvBytes,
        hsr::kCoreV75sV4SsmBytes, hsr::kCoreV75sV4ConvBytes);
    check(pv4.valid, "[P0-3] Base+V4 (37.74 MiB) HSR slice fits in 144 MiB d_shared_big_ above 80 MiB alias");
    check((pv4.slice_offset & 255ULL) == 0ULL && (pv4.ssm_offset & 255ULL) == 0ULL &&
              (pv4.conv_offset & 255ULL) == 0ULL && (pv4.v4_ssm_offset & 255ULL) == 0ULL &&
              (pv4.v4_conv_offset & 255ULL) == 0ULL,
          "[P0-3] All 4 Base+V4 HSR slice offsets are 256-B aligned");
    check(pv4.slice_offset >= alias_80, "[P0-3] Base+V4 HSR slice disjoint from active aliases");
    check(pv4.conv_offset >= pv4.ssm_offset + pv4.ssm_bytes, "[P0-3] conv disjoint from ssm");
    check(pv4.v4_ssm_offset >= pv4.conv_offset + pv4.conv_bytes, "[P0-3] v4_ssm disjoint from conv");
    check(pv4.v4_conv_offset >= pv4.v4_ssm_offset + pv4.v4_ssm_bytes, "[P0-3] v4_conv disjoint from v4_ssm");
    check(pv4.v4_conv_offset + pv4.v4_conv_bytes <= sb_144, "[P0-3] Base+V4 slice fits strictly inside d_shared_big_");
    check(pv4.total_slice_bytes == hsr::kCoreV75sTotalWithV4Bytes,
          "[P0-3] Exact Core v7.5-S Base+V4 total bytes = 39,567,360 (37.734 MiB)");

    // Alias at 110 MiB fits Base-only (30.19 MiB) but MUST fail-close for Base+V4 (37.74 MiB)!
    const size_t alias_110 = 110ULL << 20;
    const auto p_base_110 = hsr::plan_shared_big_gdp_snapshot_slice(
        sb_144, alias_110, hsr::kCoreV75sSsmBytes, hsr::kCoreV75sConvBytes);
    const auto p_v4_110 = hsr::plan_shared_big_gdp_snapshot_slice(
        sb_144, alias_110,
        hsr::kCoreV75sSsmBytes, hsr::kCoreV75sConvBytes,
        hsr::kCoreV75sV4SsmBytes, hsr::kCoreV75sV4ConvBytes);
    check(p_base_110.valid && !p_v4_110.valid,
          "[P0-3] Fail-closed when d_shared_big_ tail fits Base (30.19 MiB) but not Base+V4 (37.74 MiB)");

    // Fail-closed on partial V4 pair (only one of v4_ssm / v4_conv non-zero) or overflow.
    check(!hsr::plan_shared_big_gdp_snapshot_slice(
              sb_144, 0, hsr::kCoreV75sSsmBytes, hsr::kCoreV75sConvBytes, hsr::kCoreV75sV4SsmBytes, 0).valid,
          "[P0-3] Fail-closed when v4_ssm > 0 and v4_conv == 0");
    check(!hsr::plan_shared_big_gdp_snapshot_slice(
              sb_144, 0, hsr::kCoreV75sSsmBytes, hsr::kCoreV75sConvBytes, 0, hsr::kCoreV75sV4ConvBytes).valid,
          "[P0-3] Fail-closed when v4_ssm == 0 and v4_conv > 0");
    check(!hsr::plan_shared_big_gdp_snapshot_slice(
              sb_144, 0, hsr::kCoreV75sSsmBytes, hsr::kCoreV75sConvBytes,
              std::numeric_limits<size_t>::max() - 16, 1024).valid,
          "[P0-3] Fail-closed on V4 size_t overflow");

    // AK5 ring dynamic resize from Base -> Base+V4 & 0-ULP roundtrip of all 4 banks.
    ak5::Ak5Gdp3SnapshotRing ring;
    ring.set_interval(512);
    const size_t base_sz = 1024;
    const size_t v4_sz = 1280; // base + v4
    check(ring.ensure_allocated(base_sz), "[P0-3] AK5 initial Base allocation succeeds");
    auto* s0 = ring.acquire_next_fifo_slot(1, 512, 0xABCULL);
    check(s0 != nullptr && s0->state_bytes == base_sz, "[P0-3] AK5 Base capture ok");
    // Now V4 loads dynamically -> ensure_allocated resizes cleanly and drops incompatible slots.
    check(ring.ensure_allocated(v4_sz), "[P0-3] AK5 dynamic resize to Base+V4 succeeds");
    check(ring.select_rollback_slot(512, 1) == nullptr,
          "[P0-3] AK5 old Base slot cleanly invalidated after V4 resize");
    auto* sv4 = ring.acquire_next_fifo_slot(1, 1024, 0xDEFULL);
    check(sv4 != nullptr && sv4->state_bytes == v4_sz && sv4->pinned_buf != nullptr,
          "[P0-3] AK5 V4 slot acquired");
    if (sv4 && sv4->pinned_buf) {
        auto* buf = static_cast<uint8_t*>(sv4->pinned_buf);
        for (size_t i = 0; i < v4_sz; ++i) buf[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        const auto* picked = ring.select_rollback_slot(1200, 1);
        check(picked == sv4, "[P0-3] AK5 V4 rollback selects exact V4 checkpoint");
        bool exact = true;
        const auto* rbuf = static_cast<const uint8_t*>(picked->pinned_buf);
        for (size_t i = 0; i < v4_sz; ++i) {
            if (rbuf[i] != static_cast<uint8_t>((i * 37u + 11u) & 0xFFu)) { exact = false; break; }
        }
        check(exact, "[P0-3] AK5 V4 4-bank buffer roundtrip is 0-ULP bit-exact");
    }
}

// ---------------------------------------------------------------------------
// 2. [P0-4] Ak5Gdp3SnapshotRing::invalidate_after preserves pre-HSR history
// ---------------------------------------------------------------------------
void test_p0_4_ak5_invalidate_after() {
    namespace ak5 = hf::nemochonk::ak5;
    ak5::Ak5Gdp3SnapshotRing ring;
    ring.set_interval(1024);
    check(ring.ensure_allocated(256), "[P0-4] AK5 ring allocates");

    check(ring.acquire_next_fifo_slot(7, 1024, 0x101ULL) != nullptr, "[P0-4] capture @ 1024");
    check(ring.acquire_next_fifo_slot(7, 2048, 0x202ULL) != nullptr, "[P0-4] capture @ 2048");
    check(ring.acquire_next_fifo_slot(7, 3072, 0x303ULL) != nullptr, "[P0-4] capture @ 3072");

    // HSR rewind to target_pos=2500 MUST invalidate 3072 while keeping 1024 & 2048 valid!
    ring.invalidate_after(2500);
    const auto* s_hi = ring.select_rollback_slot(4000, 7);
    const auto* s_mid = ring.select_rollback_slot(2048, 7);
    const auto* s_lo = ring.select_rollback_slot(1500, 7);
    check(s_hi != nullptr && s_hi->token_pos == 2048 && s_hi->token_prefix_hash == 0x202ULL,
          "[P0-4] invalidate_after(2500) drops 3072 and preserves 2048");
    check(s_mid != nullptr && s_mid->token_pos == 2048,
          "[P0-4] checkpoint at exact boundary <= 2500 preserved");
    check(s_lo != nullptr && s_lo->token_pos == 1024 && s_lo->token_prefix_hash == 0x101ULL,
          "[P0-4] older pre-HSR checkpoint 1024 preserved intact");
}

// ---------------------------------------------------------------------------
// 3. [P1-2] Multi-Chunk HSR Coupled DICE Seed Parity & Zero Cross-Chunk Reuse
// ---------------------------------------------------------------------------
void test_p1_2_multichunk_dice_coupling() {
    namespace hsr = hf::nemochonk::hsr;
    const uint64_t round_seed = 0xDEADBEEFCAFE1234ULL;

    for (int max_k : {1, 3, 4, 5, 7, 16}) {
        const int stride = max_k + 1;
        std::unordered_set<uint64_t> seen_keys;
        std::unordered_set<uint64_t> seen_chunk_seeds;
        bool all_exact = true;
        for (int j = 0; j <= hsr::kMaxK1; ++j) {
            const int chunk_base = (j / stride) * stride;
            const int local_row = j % stride;
            const uint64_t step_seed = hsr::hsr_derive_step_seed_chunked(round_seed, j, max_k);
            const uint64_t chunk_seed = hsr::hsr_derive_chunk_round_seed(round_seed, chunk_base);
            if (local_row == 0) seen_chunk_seeds.insert(chunk_seed);

            // Draft runs M=1 (m=0) with step_seed; Verify runs chunk at chunk_base with row m=local_row.
            for (uint32_t v : {0u, 1u, 42u, 131071u}) {
                const uint64_t k_draft = gpu_sampler_hash_key(step_seed, 0, v);
                const uint64_t k_verify = gpu_sampler_hash_key(chunk_seed, local_row, v);
                if (k_draft != k_verify) all_exact = false;
                if (gpu_sampler_hash_gumbel(step_seed, 0, v) !=
                    gpu_sampler_hash_gumbel(chunk_seed, local_row, v)) {
                    all_exact = false;
                }
            }
            seen_keys.insert(gpu_sampler_hash_key(step_seed, 0, 7u));
        }
        check(all_exact, "[P1-2] Draft(m=0, step_seed) and Verify(m=local_row, chunk_seed) produce BIT-IDENTICAL GPU Gumbel keys");
        check(seen_keys.size() == static_cast<size_t>(hsr::kMaxK1 + 1),
              "[P1-2] Zero Gumbel seed collision/reuse across all 25 steps and chunks");
        const size_t expected_chunks = static_cast<size_t>(hsr::kMaxK1 / stride + 1);
        check(seen_chunk_seeds.size() == expected_chunks,
              "[P1-2] Strictly distinct chunk_seed per verify chunk");
    }

    // End-to-end multi-chunk (max_verify_k=5, single_pass_only=false) sampled T=0.7 HSR test
    // where verify_chunk uses ONLY verify_round_seed + step_offset (exact mirror of EngineHsrOps!).
    constexpr int kVocab = 20;
    struct GpuMirrorOps {
        int32_t pos = 0;
        uint64_t st = 0x55AA55AA12345678ULL;
        int32_t snap_pos = 0;
        uint64_t snap_st = 0;
        bool vram_only = false;
        int max_k = 5;
        int multi_chunk_rounds = 0;
        double clk = 0.0;

        static uint64_t adv(uint64_t s, int32_t p, int64_t tok) noexcept {
            return hsr::splitmix64(s ^ (static_cast<uint64_t>(p) * 0x9E3779B97F4A7C15ULL) ^
                                   (static_cast<uint64_t>(tok) * 0xBF58476D1CE4E5B9ULL));
        }
        static void target_logits(int32_t p, int64_t tok, uint64_t s, float out[kVocab]) noexcept {
            const uint64_t h = adv(s, p, tok);
            for (int v = 0; v < kVocab; ++v) {
                const uint64_t hv = hsr::splitmix64(h ^ static_cast<uint64_t>(v) * hsr::kHsrSamplerRowMix);
                out[v] = static_cast<float>((static_cast<double>(hv >> 11) * (1.0 / 9007199254740992.0) - 0.5) * 4.0);
            }
            out[static_cast<int>((h >> 40) % kVocab)] += 4.0f;
        }
        static void draft_logits(int32_t p, int64_t tok, uint64_t s, float out[kVocab]) noexcept {
            target_logits(p, tok, s, out);
            // Match target ~95% so multi-chunk verify spans chunk 0 -> chunk 1 -> chunk 2!
            if ((p % 23) == 19) out[(p * 3) % kVocab] += 6.0f;
        }

        bool snapshot_gdp(int) noexcept { snap_pos = pos; snap_st = st; return true; }
        bool set_vram_only(bool on) noexcept { vram_only = on; return true; }
        int64_t draft_step(int64_t in_tok, int32_t p, float temp, uint64_t step_seed,
                           int, float& out_prob, const float*& out_q, int& out_q_dim) {
            float logits[kVocab];
            draft_logits(p, in_tok, st, logits);
            const int32_t tok = gpu_gumbel_sample_row(logits, kVocab, temp, step_seed, /*m=*/0);
            st = adv(st, pos, in_tok);
            ++pos;
            out_prob = 0.9f;
            out_q = nullptr;
            out_q_dim = 0;
            clk += 2.8;
            return tok;
        }
        bool restore_gdp_and_rewind(int32_t p0) noexcept {
            if (p0 != snap_pos) return false;
            pos = snap_pos;
            st = snap_st;
            vram_only = false;
            return true;
        }
        bool verify_chunk(int64_t pending_tok, const int64_t* drafts, int chunk_k,
                          float temp, uint64_t verify_round_seed, const uint64_t*,
                          int step_offset, int& out_acc, int64_t& out_next) {
            if (step_offset > 0) ++multi_chunk_rounds;
            // Exact mirror of nemochonk_http_server.cpp EngineHsrOps::verify_chunk!
            const uint64_t chunk_seed = hsr::hsr_derive_chunk_round_seed(verify_round_seed, step_offset);
            int32_t sp = pos;
            uint64_t ss = st;
            int64_t cur = pending_tok;
            out_acc = 0;
            out_next = -1;
            for (int r = 0; r <= chunk_k; ++r) {
                float logits[kVocab];
                target_logits(sp, cur, ss, logits);
                const int32_t tgt = gpu_gumbel_sample_row(logits, kVocab, temp, chunk_seed, /*m=*/r);
                if (r < chunk_k && tgt == static_cast<int32_t>(drafts[r])) {
                    ++out_acc;
                    ss = adv(ss, sp, cur);
                    ++sp;
                    cur = drafts[r];
                } else {
                    out_next = tgt;
                    break;
                }
            }
            cur = pending_tok;
            for (int i = 0; i <= out_acc; ++i) {
                st = adv(st, pos, cur);
                ++pos;
                if (i < out_acc) cur = drafts[i];
            }
            clk += 65.0;
            return true;
        }
        double now_ms() const noexcept { return clk; }
    };

    hsr::HsrConfig cfg{};
    cfg.enabled = true;
    cfg.max_k1 = 16;
    hsr::HsrDinkelbachController ctrl(cfg);
    ctrl.seed_timings(65.6, hsr::kDefaultTFastMsPerTok, hsr::kDefaultTVerifyPerTokMs, 0.95);
    GpuMirrorOps eng;
    uint64_t rng = 0x13579BDF2468ACE0ULL;
    int64_t pending = 3;
    int32_t opos = 0;
    uint64_t ost = 0x55AA55AA12345678ULL;
    int64_t opending = 3;
    int mismatches = 0;
    int total_emitted = 0;

    while (total_emitted < 256) {
        hsr::HsrRoundRequest req{};
        req.pending_token = pending;
        req.pos_start = eng.pos;
        req.post_spill = true;
        req.max_emit = 320 - total_emitted;
        req.max_verify_k = 5;
        req.single_pass_only = false; // Force multi-chunk verification!
        req.temperature = 0.7f;
        req.rng_state = &rng;
        const auto r = hsr::run_hsr_macro_round(ctrl, eng, req);
        check(r.engaged && !r.verify_failed, "[P1-2] Multi-chunk sampled HSR round engaged cleanly");
        if (!r.engaged) break;
        for (int j = 0; j < r.accepted_count; ++j) {
            float logits[kVocab];
            GpuMirrorOps::target_logits(opos, opending, ost, logits);
            const int32_t exp = gpu_gumbel_sample_row(logits, kVocab, 0.7f, r.step_seeds[static_cast<size_t>(j)], 0);
            if (r.accepted_tokens[static_cast<size_t>(j)] != exp) ++mismatches;
            ost = GpuMirrorOps::adv(ost, opos, opending);
            ++opos;
            opending = exp;
            ++total_emitted;
        }
        {
            float logits[kVocab];
            GpuMirrorOps::target_logits(opos, opending, ost, logits);
            const int32_t exp = gpu_gumbel_sample_row(
                logits, kVocab, 0.7f, r.step_seeds[static_cast<size_t>(r.accepted_count)], 0);
            if (r.next_token != exp) ++mismatches;
            ost = GpuMirrorOps::adv(ost, opos, opending);
            ++opos;
            opending = exp;
            ++total_emitted;
        }
        pending = r.next_token;
    }
    check(eng.multi_chunk_rounds >= 5, "[P1-2] Multi-chunk verification genuinely executed chunk 1+ passes");
    check(mismatches == 0 && total_emitted >= 256,
          "[P1-2] Multi-chunk coupled DICE T=0.7 has EXACT 0 token mismatches vs Full-8M oracle (TVD=0)");
}

// ---------------------------------------------------------------------------
// 4. [P0-2] DualCcdVcacheCoIndexer High-Contention seq_cst Dekker Stress
// ---------------------------------------------------------------------------
void test_p0_2_dualccd_dekker_stress() {
    namespace dc = hf::nemochonk::dualccd_coindex;
    constexpr int32_t kRows = 2048;
    constexpr int32_t kTopK = 32;
    std::vector<uint8_t> idx_k(static_cast<size_t>(kRows) * dc::kIdxKRowBytesI4, 0u);
    for (size_t i = 0; i < idx_k.size(); ++i) {
        idx_k[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
    }
    std::array<float, 4 * 128> iq{};
    std::array<float, 4> iw{1.0f, 0.5f, 0.75f, 0.25f};
    for (size_t i = 0; i < iq.size(); ++i) iq[i] = 0.01f * static_cast<float>((i % 13) - 6);

    dc::DualCcdVcacheCoIndexer co(4, /*pin_threads=*/false, /*idle_spin_iters=*/64);
    check(co.start(), "[P0-2] DualCcdVcacheCoIndexer started for Dekker race stress");

    std::array<int32_t, kTopK> out_idx{};
    std::array<float, kTopK> out_sc{};
    int32_t out_cnt = 0;
    const std::array<int32_t, 8> valid_blks{0, 3, 7, 11, 15, 20, 25, 31};
    const std::array<int32_t, 4> oob_blks{-1, 999, 1000, -5}; // forces empty prefetch_block_list_ path!

    for (int iter = 0; iter < 400; ++iter) {
        if ((iter % 7) == 0) {
            (void)co.submit_lookahead_prefetch(idx_k.data(), kRows, oob_blks.data(), 4);
        } else {
            (void)co.submit_lookahead_prefetch(idx_k.data(), kRows, valid_blks.data(), 8);
        }
        if ((iter % 3) == 0) {
            co.cancel_prefetch();
        }
        const uint64_t g = co.submit_exact_query(
            iq.data(), iw.data(), idx_k.data(), kRows, kTopK, nullptr, 0,
            out_idx.data(), out_sc.data(), &out_cnt);
        co.wait_done(g);
        if (out_cnt != kTopK) {
            check(false, "[P0-2] exact query returned expected topk count under Dekker stress");
            break;
        }
    }
    co.cancel_prefetch();
    co.stop();
    check(out_cnt == kTopK, "[P0-2] 400-round rapid prefetch/abort/cancel/OOB/query Dekker stress clean");
}

// ---------------------------------------------------------------------------
// 5. [P2-1] RqBalsa18 multi-chunk chunk_rows % 8 == 0 alignment guard
// ---------------------------------------------------------------------------
void test_p2_1_rqbalsa18_alignment() {
    namespace rq = hf::nemochonk::rqbalsa18_inplace;
    // Multi-chunk with 25 * 18 B staging (< 256 rows) MUST round chunk_rows down to 24 (% 8 == 0).
    const auto p = rq::make_rqbalsa18_morph_plan(1024, 64, 25ULL * rq::kRq18RowBytes, 25);
    check(p.ok && p.chunk_rows == 24 && (p.chunk_rows & 7) == 0,
          "[P2-1] Multi-chunk RqBalsa18 plan rounds chunk_rows to multiple of 8 (25 -> 24)");

    // Multi-chunk with < 8 * 18 B staging MUST fail closed (ok == false).
    const auto p_fail = rq::make_rqbalsa18_morph_plan(1024, 64, 7ULL * rq::kRq18RowBytes, 7);
    check(!p_fail.ok, "[P2-1] Multi-chunk RqBalsa18 plan fails closed when staging < 8 rows (144 B)");

    // Single-chunk small n_rows=5 still succeeds (r0 == 0 is always 16-B aligned).
    const auto p_single = rq::make_rqbalsa18_morph_plan(1024, 5, 5ULL * rq::kRq18RowBytes, 5);
    check(p_single.ok && p_single.chunk_rows == 5,
          "[P2-1] Single-chunk small morph (n_rows=5) still allowed");
}

// ---------------------------------------------------------------------------
// 6. Source-Contract Verification for P0-1, P0-2, P0-4, P1-1, P1-2, P1-3
// ---------------------------------------------------------------------------
void test_source_contracts() {
    // W108-Opus: NEFON_SRC_ROOT lets the contract run against a patched tree instead of the live repo.
    const char* root_env = std::getenv("NEFON_SRC_ROOT");
    const std::string root = (root_env && root_env[0]) ? std::string(root_env)
                                                       : std::string("/home/hornung/AI/MegaSlot/nefon");
    const std::string eng_cu = read_text_file(root + "/csrc/nemochonk/nemochonk_engine.cu");
    const std::string eng_hpp = read_text_file(root + "/include/nemochonk_engine.hpp");
    const std::string srv_cpp = read_text_file(root + "/csrc/nemochonk/nemochonk_http_server.cpp");
    const std::string co_hpp = read_text_file(root + "/include/nemochonk_dualccd_vcache_coindex.hpp");

    check(!eng_cu.empty() && !eng_hpp.empty() && !srv_cpp.empty() && !co_hpp.empty(),
          "Loaded MegaSlot source files for contract checks");

    // [P0-1] TKM-MTP load_session/save_session guards
    check(eng_cu.find("if (!dig_mtp_active() && !tkm_mtp_active() && d_mtp_idx_k_cache_ != nullptr)") != std::string::npos,
          "[P0-1] TKM-MTP d_mtp_idx_k_cache_ nullptr + !tkm_mtp_active() guard present");
    check(eng_cu.find("if (tkm_mtp_active() && h_mtp_kv_pageable_ != nullptr)") != std::string::npos,
          "[P0-1] TKM-MTP h_mtp_kv_pageable_ serialize/restore present");

    // [P0-2] DualCcdVcacheCoIndexer seq_cst Dekker
    check(co_hpp.find("prefetch_abort_.exchange(true, std::memory_order_seq_cst)") != std::string::npos,
          "[P0-2] DualCcdVcacheCoIndexer uses prefetch_abort_.exchange(true, seq_cst)");
    check(co_hpp.find("active_prefetch_readers_.load(std::memory_order_seq_cst)") != std::string::npos,
          "[P0-2] DualCcdVcacheCoIndexer uses active_prefetch_readers_.load(seq_cst)");
    check(co_hpp.find("active_prefetch_readers_.fetch_add(1, std::memory_order_seq_cst)") != std::string::npos,
          "[P0-2] DualCcdVcacheCoIndexer worker uses fetch_add(1, seq_cst)");

    // [P0-3] V4 HSR + AK5 eligibility & snapshot
    check(eng_hpp.find("hsr_needs_v4_gdp_banks()") != std::string::npos,
          "[P0-3] hsr_eligible checks V4 m=2 GDP3 bank eligibility");
    check(eng_cu.find("plan.v4_ssm_offset") != std::string::npos &&
              eng_cu.find("hsr_snap_plan_.v4_conv_offset") != std::string::npos,
          "[P0-3] HSR snapshots & restores V4 m=2 GDP3 banks");

    // [P0-4] HSR fast-drafting guards
    size_t p04_guard_hits = 0;
    size_t pos = 0;
    const std::string p04_guard = "if (hsr_vram_only_dsa_mode_ || hsr_snapshot_valid_) return;";
    while ((pos = eng_cu.find(p04_guard, pos)) != std::string::npos) {
        ++p04_guard_hits;
        pos += p04_guard.size();
    }
    check(p04_guard_hits >= 2,
          "[P0-4] Both save_prefix_boundaries and ak5_maybe_capture_snapshot guard hsr_vram_only_dsa_mode_ || hsr_snapshot_valid_");
    check(eng_cu.find("ak5_ring_.invalidate_after(target_pos);") != std::string::npos,
          "[P0-4] hsr_restore_gdp_from_shared_big uses ak5_ring_.invalidate_after(target_pos)");
    size_t consume_guard_hits = 0;
    pos = 0;
    const std::string cg = "if (!hsr_vram_only_dsa_mode_) {\n        consume_gdp_spectral_anchor_steps(1);";
    while ((pos = eng_cu.find(cg, pos)) != std::string::npos) {
        ++consume_guard_hits;
        pos += cg.size();
    }
    check(consume_guard_hits >= 2,
          "[P0-4] Both eval_step and eval_step_sampled guard consume_gdp_spectral_anchor_steps/consume_dsa_cycle_span_mask_steps");

    // [P1-1] Pro VII load_session reset + native-8M decode + graph gates
    check(eng_cu.find("W99-Carbon-2 P1-1: reset Pro VII HBM2 sequence state on session load") != std::string::npos,
          "[P1-1] load_session resets Pro VII client + pro7_synced_rows_");
    check(eng_cu.find("W99-Carbon-2 P1-1: Native-8M (HugePagePinnedPool) Pro VII Phase-B decode dispatch") != std::string::npos,
          "[P1-1] Native-8M HugePagePinnedPool Pro VII decode dispatch wired above local scan");
    // W108-Opus: the blanket "!(pro7_dual_gpu_enabled_ && pro7_client_.connected()) &&" gate was
    // intentionally refined to the position-aware pro7_remote(end) (272bf2c W103 whole-graph unlock,
    // b282688 W104 append-ring/layer-bounce): graphs/append-ring stay ON for local positions and only
    // fall back when the step actually issues a Pro VII RPC. pro7_remote() itself still requires
    // pro7_ipc_connected(), so the safety intent of P1-1 is preserved.
    auto count_occ = [&](const std::string& needle) {
        size_t hits = 0, p = 0;
        while ((p = eng_cu.find(needle, p)) != std::string::npos) { ++hits; p += needle.size(); }
        return hits;
    };
    const size_t legacy_gate_hits = count_occ("!(pro7_dual_gpu_enabled_ && pro7_client_.connected()) &&");
    const size_t graph_gate_hits = count_occ("!pro7_remote(past_len + M) &&");   // can_m1_whole_graph + can_verify_graph
    const size_t ring_gate_hits = count_occ("!pro7_remote(total_pos) &&");      // append-ring + idx layer-bounce
    check(legacy_gate_hits >= 3 || (graph_gate_hits >= 2 && ring_gate_hits >= 2),
          "[P1-1] can_m1_whole_graph & can_verify_graph (and append-ring/layer-bounce) gated on Pro VII remote RPC (pro7_remote)");
    {
        const size_t pr = eng_hpp.find("bool pro7_remote(int end) const noexcept {");
        const size_t pc = (pr == std::string::npos) ? std::string::npos
                                                    : eng_hpp.find("return pro7_ipc_connected() &&", pr);
        check(pr != std::string::npos && pc != std::string::npos && pc - pr < 160,
              "[P1-1] pro7_remote(end) requires pro7_ipc_connected()");
    }

    // [P1-2] EngineHsrOps verify_chunk uses hsr_derive_chunk_round_seed
    check(srv_cpp.find("hsr_derive_chunk_round_seed(verify_round_seed, step_offset)") != std::string::npos,
          "[P1-2] EngineHsrOps::verify_chunk mixes step_offset via hsr_derive_chunk_round_seed");

    // [P1-3] Zero remaining unguarded `d_mtp_kv_cache_ && d_mtp_idx_k_cache_` in forward/verify populate sites
    check(eng_cu.find("if (has_mtp() && !save_spec_hist && d_mtp_kv_cache_ && d_mtp_idx_k_cache_)") == std::string::npos,
          "[P1-3] forward_chunk TKM-MTP gate updated");
    check(eng_cu.find("if (has_mtp() && d_mtp_kv_cache_ && d_mtp_idx_k_cache_)") == std::string::npos,
          "[P1-3] verify_draft_tokens/tree/sampled TKM-MTP gates all updated");

    // Cross-patch W99-Neon-1 x W98-T1: step_sprt_junction_ban gates HSR outer loop
    check(srv_cpp.find("persistent_enabled || sd_persistent || step_nowait || step_sprt_junction_ban") != std::string::npos,
          "[Cross-Patch] HSR outer loop defers cleanly when SPRT AK5b junction ban is active");
}

} // namespace

int main() {
    test_p0_3_v4_hsr_and_ak5();
    test_p0_4_ak5_invalidate_after();
    test_p1_2_multichunk_dice_coupling();
    test_p0_2_dualccd_dekker_stress();
    test_p2_1_rqbalsa18_alignment();
    test_source_contracts();

    std::printf("test_w99_carbon2_p0_fixes_cpu: %d/%d checks passed (%d failed)\n",
                g_checks - g_failures, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
