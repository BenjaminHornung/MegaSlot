// Wave-98 T1 CPU-only verification test + 7950X3D DDR5/V-Cache benchmark (0% GPU):
//   1. Settings registry check for NEFON_DSA_DUALCCD_VCACHE_COINDEX (Bool, default "0", 0 dupes).
//   2. resolve_hsr_round_eligible strict fail-closed matrix.
//   3. Full outer HSR macro-draft/verify end-to-end test (600+ tokens):
//      - Greedy (T=0.0) single-pass AND bounded multi-chunk (L > max_verify_k) vs Full-8M oracle: 0 mismatches.
//      - Coupled DICE (T=0.7) vs Full-8M oracle with identical seeds: 0 mismatches (TVD=0).
//      - Query-cosine drift early flush (delta_r >= 0.18), NaN query flush, exception RAII restore,
//        cancel rewind, snapshot failure fail-closed, EOS mid-draft, stop-token cut, max_tokens boundary.
//   4. Dual-CCD 96 MiB 3D V-Cache Co-Indexer test:
//      - Exact synthetic 7950X3D partition: CCD0={1..6} (6), CCD1={8..15} (8), 0 SMT collisions.
//      - Bit-exact 0-ULP score parity (AVX-512 vs scalar ref across 4,096 random/edge 72 B INT4 rows).
//      - 14-thread, 220-round lock-free mailbox stress over 65,536 INT4 72 B rows including
//        adversarial 100%-miss lookahead jumps, duplicate/OOB blocks, non-aligned tail, 64 MiB cap:
//        100.000% exact top-K parity (FN=0, 0 ULP diff) and 0 leaks under ASan/UBSan/LSan.
//      - Real Ryzen 9 7950X3D cold DDR5 (288 MiB > 128 MiB L3) & V-Cache (48 MiB) GB/s benchmark.

#include "nemochonk_dualccd_vcache_coindex.hpp"
#include "nemochonk_hsr_outer_loop.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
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

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0xCAFEBABE12345678ULL) {}
    uint64_t next_u64() noexcept {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    uint32_t next_u32() noexcept { return static_cast<uint32_t>(next_u64() >> 32); }
    float next_f32(float lo, float hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + u * (hi - lo));
    }
};

uint16_t f32_to_fp16_bits(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

bool float_bit_equal(float a, float b) noexcept {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

// ---------------------------------------------------------------------------
// 1. Settings Registry & Fail-Closed Eligibility Gate
// ---------------------------------------------------------------------------
void test_registry_and_hsr_gate() {
    const auto& defs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dupes = 0;
    const hf::settings::Spec* dualccd = nullptr;
    for (const auto& d : defs) {
        if (!seen.insert(d.name).second) ++dupes;
        if (std::strcmp(d.name, "NEFON_DSA_DUALCCD_VCACHE_COINDEX") == 0) dualccd = &d;
    }
    check(dupes == 0, "settings_registry has 0 duplicates");
    check(dualccd != nullptr, "NEFON_DSA_DUALCCD_VCACHE_COINDEX is registered");
    check(dualccd && dualccd->type == hf::settings::Type::Bool &&
              std::strcmp(dualccd->default_value, "0") == 0,
          "NEFON_DSA_DUALCCD_VCACHE_COINDEX is Bool default 0");

    // Test strict fail-closed matrix for resolve_hsr_round_eligible_gate.
    using hf::nemochonk::hsr::resolve_hsr_round_eligible_gate;
    check(!resolve_hsr_round_eligible_gate(
              false, true, 0, false, false, false, false, false, false, false, false, false, false, false, false),
          "HSR gate fails closed when NEFON_HSR_HORIZON_SPEC=0");
    check(resolve_hsr_round_eligible_gate(
              true, true, 0, false, false, false, false, false, false, false, false, false, false, false, false),
          "HSR gate allows clean eligible spilled request");
    check(!resolve_hsr_round_eligible_gate(
              true, false, 0, false, false, false, false, false, false, false, false, false, false, false, false),
          "HSR gate fails closed when engine_hsr_eligible=false (pre-spill/tainted/non-K4V2)");
    check(!resolve_hsr_round_eligible_gate(
              true, true, true, 0, false, false, false, false, false, false, false, false, false, false, false),
          "HSR gate fails closed on return_logprobs");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 5, false, false, false, false, false, false, false, false, false, false, false),
          "HSR gate fails closed on top_logprobs > 0");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 0, true, false, false, false, false, false, false, false, false, false, false),
          "HSR gate fails closed on SpecSplice-K12");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 0, false, true, false, false, false, false, false, false, false, false, false),
          "HSR gate fails closed on Grammar Spec-Pack");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 0, false, false, true, false, false, false, false, false, false, false, false),
          "HSR gate fails closed on batch_slab_mode");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 0, false, false, false, true, false, false, false, false, false, false, false),
          "HSR gate fails closed on in_guest_mode");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 0, false, false, false, false, true, false, false, false, false, false, false),
          "HSR gate fails closed on grammar/constrained step");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 0, false, false, false, false, false, true, false, false, false, false, false),
          "HSR gate fails closed on deepconf");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 0, false, false, false, false, false, false, true, false, false, false, false),
          "HSR gate fails closed on force_tool");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 0, false, false, false, false, false, false, false, true, false, false, false),
          "HSR gate fails closed on clm_residual");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 0, false, false, false, false, false, false, false, false, true, false, false),
          "HSR gate fails closed on penalties/bias");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 0, false, false, false, false, false, false, false, false, false, true, false),
          "HSR gate fails closed on persistent/nowait");
    check(!resolve_hsr_round_eligible_gate(
              true, true, false, 0, false, false, false, false, false, false, false, false, false, false, true),
          "HSR gate fails closed on think_loop/due");

    // Verify estimate_hsr_t_scan_ms scaling.
    namespace hsr = hf::nemochonk::hsr;
    check(hsr::estimate_hsr_t_scan_ms(524288, 524288, false, true) == 0.0,
          "estimate_hsr_t_scan_ms is 0.0 pre-spill");
    check(hsr::estimate_hsr_t_scan_ms(1048576, 524288, true, true) > 2.6,
          "estimate_hsr_t_scan_ms @ 1M Box64 exceeds 2.6 ms crossover");
    const double t8m = hsr::estimate_hsr_t_scan_ms(8388608, 524288, true, true);
    check(t8m > 60.0 && t8m < 80.0, "estimate_hsr_t_scan_ms @ 8M Box64 ~65-70 ms");
}

// ---------------------------------------------------------------------------
// 2. Full Outer HSR Macro-Loop End-to-End Test (600+ tokens, TVD=0)
// ---------------------------------------------------------------------------
struct MockHsrWorld {
    static constexpr int kVocab = 24;
    static constexpr int kQDim = 16;
    static constexpr int32_t kEosToken = 2;
    static constexpr int32_t kStopToken = 3;

    // Exact Full-8M oracle logits as pure deterministic function of (pos, prev_tok, gdp_hash).
    static uint64_t advance_state(uint64_t state, int32_t pos, int64_t tok) noexcept {
        return hf::nemochonk::hsr::splitmix64(
            state ^ (static_cast<uint64_t>(static_cast<uint32_t>(pos)) * 0x9E3779B97F4A7C15ULL) ^
            (static_cast<uint64_t>(static_cast<uint32_t>(tok)) * 0xBF58476D1CE4E5B9ULL));
    }

    static void full_8m_logits(int32_t pos, int64_t prev_tok, uint64_t state, float out[kVocab]) noexcept {
        const uint64_t h = advance_state(state, pos, prev_tok);
        for (int v = 0; v < kVocab; ++v) {
            const uint64_t hv = hf::nemochonk::hsr::splitmix64(h ^ static_cast<uint64_t>(v) * 0x517cc1b727220a95ULL);
            const double u = static_cast<double>(hv >> 11) * (1.0 / 9007199254740992.0);
            out[v] = static_cast<float>((u - 0.5) * 6.0);
        }
        // Keep EOS/stop out of regular stream unless caller overrides.
        out[kEosToken] = -20.0f;
        out[kStopToken] = -20.0f;
        // Inject sharp needle peak so greedy & T=0.7 are realistic.
        const int peak = static_cast<int>((h >> 40) % (kVocab - 4)) + 4;
        out[peak] += 4.5f;
    }

    // VRAM-only mFlashKV logits agree with Full-8M ~93% of positions, diverge on periodic needle shifts.
    static void vram_only_logits(int32_t pos, int64_t prev_tok, uint64_t state, float out[kVocab]) noexcept {
        full_8m_logits(pos, prev_tok, state, out);
        if ((pos % 17) == 9) {
            // Simulated unseen needle pivot: shift logit winner so Full-8M catches exact divergence!
            const int alt = static_cast<int>((static_cast<uint64_t>(pos) * 7ULL + 5ULL) % (kVocab - 4)) + 4;
            out[alt] += 9.0f;
        }
    }

    static void query_vec(int32_t /*pos*/, bool drift_here, bool nan_here, float out[kQDim]) noexcept {
        for (int i = 0; i < kQDim; ++i) {
            out[i] = (i == 0) ? 1.0f : (0.01f * static_cast<float>((i % 5) - 2));
        }
        if (drift_here) {
            // Orthogonal flip -> delta_r ~ 1.0 >= 0.18!
            out[0] = 0.0f;
            out[1] = 1.0f;
        }
        if (nan_here) {
            out[3] = std::numeric_limits<float>::quiet_NaN();
        }
    }

    struct SimEngine {
        int32_t  pos = 0;
        uint64_t state = 0x1122334455667788ULL;
        int32_t  snap_pos = 0;
        uint64_t snap_state = 0;
        bool     snap_valid = false;
        bool     vram_only = false;
        bool     fail_snapshot = false;
        int      throw_on_draft_step = -1;
        int      drift_pos = -1;
        int      nan_pos = -1;
        int      force_eos_draft_pos = -1;
        int      max_verify_k = 16;
        int      max_seen_chunk_k = 0;
        int      restore_calls = 0;
        float    q_buf[kQDim] = {};
        double   fake_clock_ms = 0.0;

        bool snapshot_gdp(int /*max_draft_m*/) noexcept {
            if (fail_snapshot) return false;
            snap_pos = pos;
            snap_state = state;
            snap_valid = true;
            fake_clock_ms += 0.036;
            return true;
        }
        bool set_vram_only(bool on) noexcept {
            vram_only = on;
            return true;
        }
        int64_t draft_step(
            int64_t in_tok, int32_t p, float temp, uint64_t step_seed,
            int step_idx, float& out_prob, const float*& out_q, int& out_q_dim)
        {
            if (throw_on_draft_step >= 0 && step_idx == throw_on_draft_step) {
                throw std::runtime_error("simulated mid-draft fault");
            }
            if (!vram_only || p != pos) {
                throw std::runtime_error("draft_step invariant violated");
            }
            float logits[kVocab];
            vram_only_logits(pos, in_tok, state, logits);
            if (force_eos_draft_pos == pos) {
                logits[kEosToken] = 50.0f;
            }
            const int32_t tok = hf::nemochonk::hsr::hsr_sample_coupled_dice(
                logits, kVocab, temp, step_seed);
            state = advance_state(state, pos, in_tok);
            ++pos;
            out_prob = 0.9f;
            query_vec(p, (p == drift_pos), (p == nan_pos), q_buf);
            out_q = q_buf;
            out_q_dim = kQDim;
            fake_clock_ms += 2.85;
            return static_cast<int64_t>(tok);
        }
        bool restore_gdp_and_rewind(int32_t pos_start) noexcept {
            if (!snap_valid || pos_start != snap_pos) return false;
            pos = snap_pos;
            state = snap_state;
            snap_valid = false;
            vram_only = false;
            ++restore_calls;
            fake_clock_ms += 0.036;
            return true;
        }
        bool verify_chunk(
            int64_t pending_tok, const int64_t* drafts, int chunk_k,
            float temp, uint64_t /*round_seed*/, const uint64_t* step_seeds,
            int step_offset, int& out_accepted, int64_t& out_next_tok)
        {
            if (vram_only || chunk_k < 0 || chunk_k > max_verify_k) {
                return false; // OOB or still in vram_only!
            }
            if (chunk_k > max_seen_chunk_k) max_seen_chunk_k = chunk_k;
            std::vector<float> rows(static_cast<size_t>(chunk_k + 1) * kVocab, 0.0f);
            std::vector<int32_t> d32(static_cast<size_t>(chunk_k), 0);
            int32_t sim_pos = pos;
            uint64_t sim_st = state;
            int64_t cur_in = pending_tok;
            for (int r = 0; r <= chunk_k; ++r) {
                full_8m_logits(sim_pos, cur_in, sim_st, rows.data() + static_cast<size_t>(r) * kVocab);
                if (r < chunk_k) {
                    d32[static_cast<size_t>(r)] = static_cast<int32_t>(drafts[r]);
                    sim_st = advance_state(sim_st, sim_pos, cur_in);
                    ++sim_pos;
                    cur_in = drafts[r];
                }
            }
            const auto vr = hf::nemochonk::hsr::hsr_verify_draft_coupled(
                chunk_k > 0 ? d32.data() : nullptr, chunk_k, rows.data(),
                kVocab, temp, step_seeds + step_offset);
            if (!vr.valid) return false;
            out_accepted = vr.accepted_count;
            out_next_tok = vr.next_token;
            // Commit exact accepted prefix [pending_tok, drafts[0..acc-1]] onto real engine state.
            cur_in = pending_tok;
            for (int i = 0; i <= out_accepted; ++i) {
                state = advance_state(state, pos, cur_in);
                ++pos;
                if (i < out_accepted) cur_in = drafts[i];
            }
            fake_clock_ms += 65.6 + 4.72 + static_cast<double>(chunk_k + 1) * 0.3825;
            return true;
        }
        double now_ms() const noexcept { return fake_clock_ms; }
    };

    static std::vector<int64_t> run_full_sequence(
        int total_tokens,
        float temp,
        uint64_t init_seed,
        int max_verify_k,
        bool single_pass_only,
        int drift_pos,
        int nan_pos,
        int force_eos_pos,
        hf::nemochonk::hsr::HsrStats* out_stats,
        int* out_max_chunk_k,
        bool* out_all_vram_restored)
    {
        namespace hsr = hf::nemochonk::hsr;
        hsr::HsrConfig cfg{};
        cfg.enabled = true;
        cfg.max_k1 = 16;
        cfg.drift_tau = 0.18f;
        hsr::HsrDinkelbachController ctrl(cfg);
        ctrl.seed_timings(65.6, hsr::kDefaultTFastMsPerTok, hsr::kDefaultTVerifyPerTokMs, 0.94);

        SimEngine eng;
        eng.max_verify_k = max_verify_k;
        eng.drift_pos = drift_pos;
        eng.nan_pos = nan_pos;
        eng.force_eos_draft_pos = force_eos_pos;

        uint64_t rng = init_seed;
        int64_t pending = 7;
        std::vector<int64_t> emitted;
        emitted.reserve(static_cast<size_t>(total_tokens));

        while (static_cast<int>(emitted.size()) < total_tokens) {
            emitted.push_back(pending);
            if (static_cast<int>(emitted.size()) >= total_tokens || pending == kEosToken || pending == kStopToken) {
                break;
            }
            const int rem = total_tokens - static_cast<int>(emitted.size());
            hsr::HsrRoundRequest req{};
            req.pending_token = pending;
            req.pos_start = eng.pos;
            req.post_spill = true;
            req.max_emit = rem;
            req.think_headroom = -1;
            req.max_verify_k = max_verify_k;
            req.single_pass_only = single_pass_only;
            req.temperature = temp;
            req.drift_tau = cfg.drift_tau;
            req.rng_state = &rng;
            req.is_stop_or_eos = [](int64_t t) noexcept { return t == kEosToken || t == kStopToken; };

            const auto res = hsr::run_hsr_macro_round(ctrl, eng, req);
            if (res.engaged) {
                for (int i = 0; i < res.accepted_count; ++i) {
                    const int64_t t = res.accepted_tokens[static_cast<size_t>(i)];
                    emitted.push_back(t);
                    if (static_cast<int>(emitted.size()) >= total_tokens || t == kEosToken || t == kStopToken) {
                        goto done;
                    }
                }
                pending = res.next_token;
            } else {
                // Exact fallback single step consuming same RNG seed convention for T>0 oracle parity.
                const uint64_t fb_seed = hsr::hsr_derive_step_seed(hsr::splitmix64(rng), 0);
                rng = hsr::splitmix64(rng);
                int acc = 0;
                int64_t nxt = 0;
                (void)eng.verify_chunk(pending, nullptr, 0, temp, rng, &fb_seed, 0, acc, nxt);
                pending = nxt;
            }
        }
done:
        if (out_stats) *out_stats = ctrl.stats();
        if (out_max_chunk_k) *out_max_chunk_k = eng.max_seen_chunk_k;
        if (out_all_vram_restored) *out_all_vram_restored = (!eng.vram_only && !eng.snap_valid);
        return emitted;
    }

    static std::vector<int64_t> run_oracle_sequence(
        int total_tokens,
        float temp,
        const std::vector<uint64_t>& round_seeds_used)
    {
        (void)round_seeds_used;
        // Exact unaccelerated token-by-token Full-8M oracle (greedy check; sampled uses per-step check below).
        std::vector<int64_t> out;
        out.reserve(static_cast<size_t>(total_tokens));
        int32_t pos = 0;
        uint64_t st = 0x1122334455667788ULL;
        int64_t pending = 7;
        for (int i = 0; i < total_tokens; ++i) {
            out.push_back(pending);
            if (static_cast<int>(out.size()) >= total_tokens || pending == kEosToken || pending == kStopToken) break;
            float logits[kVocab];
            full_8m_logits(pos, pending, st, logits);
            const int32_t nxt = hf::nemochonk::hsr::hsr_sample_coupled_dice(logits, kVocab, temp, 0ULL);
            st = advance_state(st, pos, pending);
            ++pos;
            pending = nxt;
        }
        return out;
    }
};

void test_hsr_outer_loop_e2e() {
    namespace hsr = hf::nemochonk::hsr;
    constexpr int kLen = 640;

    // 1. 640-token greedy single-pass (max_verify_k=16) vs exact Full-8M oracle.
    hsr::HsrStats st_sp{};
    int max_ck_sp = 0;
    bool clean_sp = false;
    const auto got_sp = MockHsrWorld::run_full_sequence(
        kLen, 0.0f, 0xA1B2C3D4ULL, 16, /*single_pass_only=*/true,
        /*drift_pos=*/123, /*nan_pos=*/257, /*force_eos_pos=*/-1,
        &st_sp, &max_ck_sp, &clean_sp);
    const auto oracle_g = MockHsrWorld::run_oracle_sequence(kLen, 0.0f, {});
    check(got_sp == oracle_g, "HSR 640-tok greedy single-pass matches Full-8M oracle with 0 mismatches");
    check(clean_sp, "HSR single-pass leaves vram_only=false and snap_valid=false");
    check(max_ck_sp <= 16, "HSR single-pass respects max_verify_k=16 bound");
    check(st_sp.hsr_rounds >= 30, "HSR single-pass engaged across multi-round 640-tok stream");
    check(st_sp.hsr_early_flushes >= 2 && st_sp.hsr_nan_flushes >= 1,
          "HSR drift early flush and NaN flush both fired accurately");

    // 2. 640-token greedy bounded multi-chunk (max_verify_k=5, L > max_verify_k -> ZERO OOB!).
    hsr::HsrStats st_mc{};
    int max_ck_mc = 0;
    bool clean_mc = false;
    const auto got_mc = MockHsrWorld::run_full_sequence(
        kLen, 0.0f, 0xA1B2C3D4ULL, 5, /*single_pass_only=*/false,
        /*drift_pos=*/88, /*nan_pos=*/301, /*force_eos_pos=*/-1,
        &st_mc, &max_ck_mc, &clean_mc);
    check(got_mc == oracle_g, "HSR 640-tok greedy multi-chunk (K=5) matches Full-8M oracle with 0 mismatches");
    check(max_ck_mc <= 5, "HSR multi-chunk NEVER dispatches chunk_k > max_verify_k=5");
    check(clean_mc, "HSR multi-chunk leaves vram_only=false and snap_valid=false");

    // 3. Coupled DICE (T=0.7) 640-token exact TVD=0 verification: every emitted token matches
    //    unaccelerated Full-8M under the EXACT same pre-drawn step_seeds!
    {
        hsr::HsrConfig cfg{};
        cfg.enabled = true;
        cfg.max_k1 = 16;
        cfg.drift_tau = 0.18f;
        hsr::HsrDinkelbachController ctrl(cfg);
        ctrl.seed_timings(65.6, hsr::kDefaultTFastMsPerTok, hsr::kDefaultTVerifyPerTokMs, 0.94);

        MockHsrWorld::SimEngine eng;
        eng.drift_pos = 140;
        eng.nan_pos = 290;
        uint64_t rng = 0x5566778899AABBCCULL;
        int64_t pending = 7;
        int oracle_pos = 0;
        uint64_t oracle_st = 0x1122334455667788ULL;
        int64_t oracle_pending = 7;
        int dice_mismatches = 0;
        int total_toks = 0;
        while (total_toks < kLen) {
            hsr::HsrRoundRequest req{};
            req.pending_token = pending;
            req.pos_start = eng.pos;
            req.post_spill = true;
            req.max_emit = kLen - total_toks;
            req.max_verify_k = 16;
            req.single_pass_only = true;
            req.temperature = 0.7f;
            req.drift_tau = cfg.drift_tau;
            req.rng_state = &rng;
            const auto res = hsr::run_hsr_macro_round(ctrl, eng, req);
            if (!res.engaged) {
                if (req.max_emit <= hsr::kMinK1) {
                    // Expected clean disengage on final <= 4 tokens: fallback to exact M=1 step.
                    const uint64_t fb_seed = hsr::hsr_derive_step_seed(hsr::splitmix64(rng), 0);
                    rng = hsr::splitmix64(rng);
                    int acc = 0;
                    int64_t nxt = 0;
                    (void)eng.verify_chunk(pending, nullptr, 0, 0.7f, rng, &fb_seed, 0, acc, nxt);
                    float logits[MockHsrWorld::kVocab];
                    MockHsrWorld::full_8m_logits(oracle_pos, oracle_pending, oracle_st, logits);
                    const int64_t exp_tok = hsr::hsr_sample_coupled_dice(
                        logits, MockHsrWorld::kVocab, 0.7f, fb_seed);
                    if (nxt != exp_tok) ++dice_mismatches;
                    oracle_st = MockHsrWorld::advance_state(oracle_st, oracle_pos, oracle_pending);
                    ++oracle_pos;
                    oracle_pending = exp_tok;
                    pending = nxt;
                    ++total_toks;
                    continue;
                }
                check(false, "HSR T=0.7 coupled DICE round unexpectedly failed to engage");
                break;
            }
            // Verify EVERY emitted token [accepted..., next_token] vs token-by-token Full-8M oracle!
            for (int j = 0; j < res.accepted_count; ++j) {
                float logits[MockHsrWorld::kVocab];
                MockHsrWorld::full_8m_logits(oracle_pos, oracle_pending, oracle_st, logits);
                const int64_t exp_tok = hsr::hsr_sample_coupled_dice(
                    logits, MockHsrWorld::kVocab, 0.7f, res.step_seeds[static_cast<size_t>(j)]);
                if (res.accepted_tokens[static_cast<size_t>(j)] != exp_tok) ++dice_mismatches;
                oracle_st = MockHsrWorld::advance_state(oracle_st, oracle_pos, oracle_pending);
                ++oracle_pos;
                oracle_pending = exp_tok;
                ++total_toks;
            }
            {
                float logits[MockHsrWorld::kVocab];
                MockHsrWorld::full_8m_logits(oracle_pos, oracle_pending, oracle_st, logits);
                const int64_t exp_tok = hsr::hsr_sample_coupled_dice(
                    logits, MockHsrWorld::kVocab, 0.7f, res.step_seeds[static_cast<size_t>(res.accepted_count)]);
                if (res.next_token != exp_tok) ++dice_mismatches;
                oracle_st = MockHsrWorld::advance_state(oracle_st, oracle_pos, oracle_pending);
                ++oracle_pos;
                oracle_pending = exp_tok;
                ++total_toks;
            }
            pending = res.next_token;
        }
        check(dice_mismatches == 0 && total_toks == kLen,
              "HSR 640-tok coupled DICE T=0.7 has EXACT 0 token mismatches vs Full-8M oracle (TVD=0)");
        check(!eng.vram_only && !eng.snap_valid, "HSR T=0.7 leaves engine clean");
    }

    // 4. EOS mid-draft cut, max_tokens boundary, snapshot fail-closed, cancel, exception RAII restore.
    {
        hsr::HsrConfig cfg{};
        cfg.enabled = true;
        cfg.max_k1 = 16;
        hsr::HsrDinkelbachController ctrl(cfg);
        ctrl.seed_timings(65.6);

        // 4a. EOS mid-draft stops drafting immediately and verifies cleanly.
        MockHsrWorld::SimEngine eng_eos;
        eng_eos.force_eos_draft_pos = 3;
        uint64_t rng = 12345ULL;
        hsr::HsrRoundRequest req{};
        req.pending_token = 7;
        req.pos_start = 0;
        req.post_spill = true;
        req.max_emit = 32;
        req.max_verify_k = 16;
        req.rng_state = &rng;
        req.is_stop_or_eos = [](int64_t t) noexcept { return t == MockHsrWorld::kEosToken; };
        const auto r_eos = hsr::run_hsr_macro_round(ctrl, eng_eos, req);
        check(r_eos.engaged && r_eos.stopped_on_eos && r_eos.drafted_count == 4,
              "HSR stops drafting immediately on EOS mid-draft");

        // 4b. max_tokens boundary <= kMinK1 cleanly disengages (returns engaged=false).
        for (int rem : {1, 2, 3, 4}) {
            MockHsrWorld::SimEngine eng_b;
            hsr::HsrRoundRequest rb = req;
            rb.max_emit = rem;
            const auto r_b = hsr::run_hsr_macro_round(ctrl, eng_b, rb);
            check(!r_b.engaged && !eng_b.vram_only, "HSR disengages cleanly at max_emit <= 4");
        }

        // 4c. Snapshot failure fail-closed.
        MockHsrWorld::SimEngine eng_sf;
        eng_sf.fail_snapshot = true;
        const auto r_sf = hsr::run_hsr_macro_round(ctrl, eng_sf, req);
        check(!r_sf.engaged && r_sf.snapshot_failed && !eng_sf.vram_only,
              "HSR fail-closed aborts when GDP snapshot fails");

        // 4d. Mid-draft cancel restores exact pos & state and disables vram_only.
        MockHsrWorld::SimEngine eng_c;
        int c_calls = 0;
        hsr::HsrRoundRequest rc = req;
        rc.cancel_check = [&]() { return ++c_calls >= 3; };
        const auto r_c = hsr::run_hsr_macro_round(ctrl, eng_c, rc);
        check(!r_c.engaged && r_c.cancelled && !eng_c.vram_only && eng_c.pos == 0 && eng_c.restore_calls == 1,
              "HSR cancel cleanly restores GDP/pos and clears vram_only");

        // 4e. Mid-draft exception triggers RAII scope guard restore.
        MockHsrWorld::SimEngine eng_ex;
        eng_ex.throw_on_draft_step = 2;
        bool caught = false;
        try {
            (void)hsr::run_hsr_macro_round(ctrl, eng_ex, req);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        check(caught && !eng_ex.vram_only && !eng_ex.snap_valid && eng_ex.pos == 0 && eng_ex.restore_calls == 1,
              "HSR RAII scope guard restores GDP/pos and clears vram_only on exception");

        // 4f. Pre-spill and low T_scan auto-disengage.
        hsr::HsrRoundRequest rps = req;
        rps.post_spill = false;
        MockHsrWorld::SimEngine eng_ps;
        check(!hsr::run_hsr_macro_round(ctrl, eng_ps, rps).engaged, "HSR disengages pre-spill");
        ctrl.seed_timings(1.5);
        check(!hsr::run_hsr_macro_round(ctrl, eng_ps, req).engaged, "HSR disengages when K1* == 0");
    }

    std::printf(
        "[HSR Outer Loop] 640-tok SP: rounds=%llu drafted=%llu accepted=%llu early_flushes=%llu "
        "nan_flushes=%llu k1*=%d max_ck=%d | MC(K=5): max_ck=%d rounds=%llu\n",
        static_cast<unsigned long long>(st_sp.hsr_rounds),
        static_cast<unsigned long long>(st_sp.hsr_drafted),
        static_cast<unsigned long long>(st_sp.hsr_accepted),
        static_cast<unsigned long long>(st_sp.hsr_early_flushes),
        static_cast<unsigned long long>(st_sp.hsr_nan_flushes),
        st_sp.hsr_k1_star, max_ck_sp,
        max_ck_mc, static_cast<unsigned long long>(st_mc.hsr_rounds));
}

// ---------------------------------------------------------------------------
// 3. Dual-CCD 96 MiB 3D V-Cache Co-Indexer Tests + 7950X3D DDR5 Benchmark
// ---------------------------------------------------------------------------
void fill_random_idxk_rows(uint8_t* dst, int32_t n_rows, uint64_t seed) {
    XorShift64 rng(seed);
    for (int32_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + static_cast<size_t>(r) * hf::nemochonk::dualccd_coindex::kIdxKRowBytesI4;
        for (int b = 0; b < 64; ++b) {
            row[b] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        }
        for (int g = 0; g < 4; ++g) {
            float sc = rng.next_f32(0.001f, 0.25f);
            if ((r % 97) == 0 && g == 1) sc = 0.0f;            // zero scale edge case
            if ((r % 131) == 0 && g == 2) sc = 5.0e-5f;        // subnormal FP16 scale
            if ((r % 257) == 0 && g == 3) sc = -0.05f;         // negative scale edge case
            const uint16_t hb = f32_to_fp16_bits(sc);
            std::memcpy(row + 64 + g * 2, &hb, sizeof(hb));
        }
    }
}

void test_dualccd_partition_and_0ulp_parity() {
    namespace dc = hf::nemochonk::dualccd_coindex;
    using Entry = hf::nemochonk::pageable_gather::topology::CpuTopologyEntry;

    // Synthetic Ryzen 9 7950X3D (16C/32T): CCD0 0..7,16..23 (96 MiB), CCD1 8..15,24..31 (32 MiB).
    std::vector<Entry> entries;
    std::vector<long long> l3s;
    for (int c = 0; c < 16; ++c) {
        const int ccd = (c < 8) ? 0 : 1;
        const long long l3 = (ccd == 0) ? (96LL * 1024LL) : (32LL * 1024LL);
        entries.push_back(Entry{c, 0, c, ccd});
        l3s.push_back(l3);
        entries.push_back(Entry{c + 16, 0, c, ccd}); // SMT sibling
        l3s.push_back(l3);
    }
    const auto part = dc::partition_dual_ccd_entries(entries, l3s, 14, /*reserve_cpu0=*/true);
    const std::vector<int> exp_ccd0{1, 2, 3, 4, 5, 6};
    const std::vector<int> exp_ccd1{8, 9, 10, 11, 12, 13, 14, 15};
    check(part.is_hetero_x3d, "Synthetic 7950X3D detected as hetero X3D");
    check(part.ccd0_vcache_cpus == exp_ccd0, "CCD0 V-Cache partition is exact {1,2,3,4,5,6}");
    check(part.ccd1_clock_cpus == exp_ccd1, "CCD1 high-clock partition is exact {8,9,10,11,12,13,14,15}");
    check(part.total_workers() == 14u, "Total Dual-CCD physical workers == 14");

    // 0-ULP bit-exact parity across 4,096 random + edge rows.
    constexpr int32_t kNRows = 4096;
    std::vector<uint8_t> rows(static_cast<size_t>(kNRows) * dc::kIdxKRowBytesI4);
    fill_random_idxk_rows(rows.data(), kNRows, 0xD0A1CCD00001ULL);
    XorShift64 qrng(0x99887766ULL);
    float q[dc::kNumHeads * dc::kHeadDim];
    float w[dc::kNumHeads];
    for (float& v : q) v = qrng.next_f32(-1.5f, 1.5f);
    for (int h = 0; h < dc::kNumHeads; ++h) w[h] = (h == 2) ? -0.35f : qrng.next_f32(0.05f, 1.2f);
    dc::PreparedIdxQuery pq{};
    dc::prepare_idx_query(q, w, pq);
    int ulp_diffs = 0;
    for (int32_t r = 0; r < kNRows; ++r) {
        const uint8_t* ptr = rows.data() + static_cast<size_t>(r) * dc::kIdxKRowBytesI4;
        const float s_ref = dc::score_row_scalar_ref(pq, ptr);
        const float s_opt = dc::score_row_exact(pq, ptr);
        if (!float_bit_equal(s_ref, s_opt)) ++ulp_diffs;
    }
    check(ulp_diffs == 0, "AVX-512 vs scalar INT4 72 B row score has EXACT 0 ULP diffs across 4,096 rows");
}

void test_dualccd_mailbox_stress_and_adversarial_fn0() {
    namespace dc = hf::nemochonk::dualccd_coindex;
    constexpr int32_t kSeqLen = 65536; // 1,024 Box64 blocks
    constexpr int32_t kTopK = 2048;
    constexpr int kRounds = 220;

    std::vector<uint8_t> idx_k(static_cast<size_t>(kSeqLen) * dc::kIdxKRowBytesI4);
    fill_random_idxk_rows(idx_k.data(), kSeqLen, 0x7950E3D65536ULL);

    // Plant ultra-hot needle rows strictly in blocks [512..1023] for adversarial jump rounds!
    std::vector<int32_t> adv_planted;
    for (int i = 0; i < 32; ++i) {
        const int32_t pos = 512 * 64 + i * 997;
        if (pos >= kSeqLen) break;
        uint8_t* row = idx_k.data() + static_cast<size_t>(pos) * dc::kIdxKRowBytesI4;
        std::memset(row, 0xFFu, 64); // max nibble 15 -> +7.5
        const uint16_t big_sc = f32_to_fp16_bits(4.0f);
        for (int g = 0; g < 4; ++g) std::memcpy(row + 64 + g * 2, &big_sc, sizeof(big_sc));
        adv_planted.push_back(pos);
    }

    dc::DualCcdVcacheCoIndexer co(14, /*pin_threads=*/true);
    check(co.start(), "DualCcdVcacheCoIndexer starts cleanly with 14 workers");
    const auto& part = co.partition();
    std::printf("[DualCCD Host Topology] sysfs=%d hetero=%d ccd0=%zu (L3=%lld KiB) ccd1=%zu (L3=%lld KiB) avx512=%d\n",
                part.sysfs_detected ? 1 : 0, part.is_hetero_x3d ? 1 : 0,
                part.ccd0_count(), part.ccd0_l3_kib,
                part.ccd1_count(), part.ccd1_l3_kib,
                NEFON_DUALCCD_HAS_AVX512);
    std::printf("  CCD0 CPUs:");
    for (int c : part.ccd0_vcache_cpus) std::printf(" %d", c);
    std::printf(" | CCD1 CPUs:");
    for (int c : part.ccd1_clock_cpus) std::printf(" %d", c);
    std::printf("\n");

    // Test V-Cache prefetch cap (> kMaxVcachePrefetchBlocks clamps strictly <= 64 MiB).
    {
        std::vector<int32_t> huge_pred(static_cast<size_t>(dc::kMaxVcachePrefetchBlocks + 500), 0);
        for (size_t i = 0; i < huge_pred.size(); ++i) huge_pred[i] = static_cast<int32_t>(i % 1024);
        check(co.submit_lookahead_prefetch(idx_k.data(), kSeqLen, huge_pred.data(), static_cast<int32_t>(huge_pred.size())),
              "Lookahead prefetch accepts oversized request and clamps internally");
        co.cancel_prefetch();
        const auto ps = co.stats();
        check(ps.prefetch_blocks_issued == static_cast<uint64_t>(dc::kMaxVcachePrefetchBlocks),
              "Lookahead prefetch strictly clamps to <= 64 MiB working set cap");
        co.reset_stats();
    }

    std::vector<int32_t> got_idx(kTopK), ref_idx(kTopK);
    std::vector<float> got_sc(kTopK), ref_sc(kTopK);
    std::vector<int32_t> pred_blks, active_blks;
    XorShift64 rng(0xBADC0FFEE0DDF00DULL);

    int exact_mismatches = 0;
    int fn_count = 0;
    int adv_rounds = 0;

    for (int round = 0; round < kRounds; ++round) {
        float q[dc::kNumHeads * dc::kHeadDim];
        float w[dc::kNumHeads];
        const bool adversarial_jump = ((round % 4) == 0);
        if (adversarial_jump) {
            ++adv_rounds;
            // Positive query aligns maximally with planted high-value needles in [512..1023],
            // while lookahead prefetches ONLY [0..127] (100% miss rate!).
            for (float& v : q) v = 0.5f;
            for (float& v : w) v = 1.0f;
            pred_blks.clear();
            for (int32_t b = 0; b < 128; ++b) pred_blks.push_back(b);
            active_blks.clear();
            for (int32_t b = 512; b < 1024; ++b) active_blks.push_back(b);
        } else {
            for (float& v : q) v = rng.next_f32(-1.0f, 1.0f);
            for (float& v : w) v = rng.next_f32(0.1f, 1.5f);
            pred_blks.clear();
            for (int32_t b = 0; b < 256; ++b) pred_blks.push_back((b * 3 + round) % 1024);
            active_blks = pred_blks;
            // Add 20% unpredicted delta blocks + duplicate + OOB block IDs.
            for (int32_t b = 0; b < 64; ++b) active_blks.push_back((round * 17 + b * 11) % 1024);
            if ((round % 5) == 0) {
                active_blks.push_back(-3);
                active_blks.push_back(1024);
                active_blks.push_back(99999);
                active_blks.push_back(active_blks[0]); // duplicate
            }
        }

        (void)co.submit_lookahead_prefetch(
            idx_k.data(), kSeqLen, pred_blks.data(), static_cast<int32_t>(pred_blks.size()));

        const bool full_scan = ((round % 11) == 0);
        const int32_t* ab_ptr = full_scan ? nullptr : active_blks.data();
        const int32_t ab_cnt = full_scan ? 0 : static_cast<int32_t>(active_blks.size());

        const int32_t got_n = co.score_exact_sync(
            q, w, idx_k.data(), kSeqLen, kTopK, ab_ptr, ab_cnt, got_idx.data(), got_sc.data());
        const int32_t ref_n = dc::score_exact_single_threaded_ref(
            q, w, idx_k.data(), kSeqLen, kTopK, ab_ptr, ab_cnt, ref_idx.data(), ref_sc.data());

        if (got_n != ref_n) {
            ++exact_mismatches;
            continue;
        }
        std::unordered_set<int32_t> got_set(got_idx.begin(), got_idx.begin() + got_n);
        for (int32_t i = 0; i < ref_n; ++i) {
            if (got_idx[static_cast<size_t>(i)] != ref_idx[static_cast<size_t>(i)] ||
                !float_bit_equal(got_sc[static_cast<size_t>(i)], ref_sc[static_cast<size_t>(i)])) {
                ++exact_mismatches;
            }
            if (got_set.find(ref_idx[static_cast<size_t>(i)]) == got_set.end()) ++fn_count;
        }
        if (adversarial_jump && !full_scan) {
            for (int32_t p : adv_planted) {
                if (got_set.find(p) == got_set.end()) ++fn_count;
            }
        }
    }

    check(exact_mismatches == 0, "Dual-CCD 220 rounds (incl. adversarial 100%-miss jumps): 0 exact/0-ULP mismatches");
    check(fn_count == 0, "Dual-CCD 220 rounds: EXACT FN = 0 (all planted unseen needles retrieved)");

    // Edge cases: non-block-aligned seq_len, topk > seq_len, seq_len == 0.
    {
        float q[dc::kNumHeads * dc::kHeadDim];
        float w[dc::kNumHeads];
        for (float& v : q) v = 0.25f;
        for (float& v : w) v = 1.0f;
        const int32_t tail_len = 65501;
        const int32_t gn_t = co.score_exact_sync(
            q, w, idx_k.data(), tail_len, 256, nullptr, 0, got_idx.data(), got_sc.data());
        const int32_t rn_t = dc::score_exact_single_threaded_ref(
            q, w, idx_k.data(), tail_len, 256, nullptr, 0, ref_idx.data(), ref_sc.data());
        bool tail_ok = (gn_t == rn_t);
        for (int32_t i = 0; i < rn_t && tail_ok; ++i) {
            tail_ok = (got_idx[i] == ref_idx[i]) && float_bit_equal(got_sc[i], ref_sc[i]);
        }
        check(tail_ok, "Dual-CCD handles non-block-aligned seq_len=65501 with 0-ULP parity");

        const int32_t gn_s = co.score_exact_sync(
            q, w, idx_k.data(), 17, 2048, nullptr, 0, got_idx.data(), got_sc.data());
        check(gn_s == 17, "Dual-CCD clamps topk > seq_len to exact 17");

        const int32_t gn_0 = co.score_exact_sync(
            q, w, idx_k.data(), 0, 2048, nullptr, 0, got_idx.data(), got_sc.data());
        check(gn_0 == 0, "Dual-CCD returns 0 cleanly on seq_len == 0");
    }

    const auto cs = co.stats();
    std::printf("[DualCCD Stress] rounds=%llu adv_rounds=%d rows=%llu prefetch_rounds=%llu aborts=%llu FN=%d mismatches=%d\n",
                static_cast<unsigned long long>(cs.query_rounds), adv_rounds,
                static_cast<unsigned long long>(cs.rows_scored),
                static_cast<unsigned long long>(cs.prefetch_rounds),
                static_cast<unsigned long long>(cs.prefetch_aborts),
                fn_count, exact_mismatches);

    co.stop();
    check(!co.running(), "DualCcdVcacheCoIndexer stops cleanly (0 leaked threads)");
    co.stop(); // idempotent double stop
}

#if !defined(__SANITIZE_ADDRESS__)
void bench_dualccd_ddr5_bandwidth() {
    namespace dc = hf::nemochonk::dualccd_coindex;
    // 4,194,304 rows * 72 B = 288.00 MiB (2.25x larger than 96 + 32 MiB total L3 -> TRUE cold DDR5!).
    constexpr int32_t kColdRows = 4194304;
    constexpr int32_t kVcacheRows = 699050; // 48.00 MiB (fits inside CCD0 96 MiB 3D V-Cache!)
    constexpr int32_t kTopK = 2048;

    std::vector<uint8_t> buf(static_cast<size_t>(kColdRows) * dc::kIdxKRowBytesI4);
    fill_random_idxk_rows(buf.data(), 65536, 0x7950E3DBEC01ULL);
    const size_t tile_bytes = static_cast<size_t>(65536) * dc::kIdxKRowBytesI4;
    for (size_t off = tile_bytes; off < buf.size(); off += tile_bytes) {
        const size_t cp = std::min(tile_bytes, buf.size() - off);
        std::memcpy(buf.data() + off, buf.data(), cp);
    }
    // Plant realistic sparse needle scales (~0.5%) in the first tile so heap threshold reflects
    // true long-context selectivity instead of 64x identical top-K ties.
    const uint16_t needle_sc = f32_to_fp16_bits(1.5f);
    for (int32_t r = 0; r < kColdRows; r += 1024) {
        uint8_t* p = buf.data() + static_cast<size_t>(r) * dc::kIdxKRowBytesI4;
        for (int g = 0; g < 4; ++g) std::memcpy(p + 64 + g * 2, &needle_sc, sizeof(needle_sc));
    }
    XorShift64 brng(0x13579BDFULL);
    float q[dc::kNumHeads * dc::kHeadDim];
    float w[dc::kNumHeads];
    for (int i = 0; i < dc::kNumHeads * dc::kHeadDim; ++i) q[i] = brng.next_f32(-1.0f, 1.0f);
    for (int h = 0; h < dc::kNumHeads; ++h) w[h] = brng.next_f32(0.1f, 1.2f);

    std::vector<int32_t> out_idx(kTopK);
    std::vector<float> out_sc(kTopK);

    dc::DualCcdVcacheCoIndexer co(14, /*pin_threads=*/true);
    co.start();

    // Warmup + Cold DDR5 streaming bench (288 MiB * 5 iters).
    (void)co.score_exact_sync(q, w, buf.data(), kColdRows, kTopK, nullptr, 0, out_idx.data(), out_sc.data());
    constexpr int kColdIters = 5;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kColdIters; ++it) {
        (void)co.score_exact_sync(q, w, buf.data(), kColdRows, kTopK, nullptr, 0, out_idx.data(), out_sc.data());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kColdIters;
    const double cold_bytes = static_cast<double>(kColdRows) * static_cast<double>(dc::kIdxKRowBytesI4);
    const double cold_gbs = (cold_bytes / (cold_ms * 1.0e-3)) / 1.0e9;

    // Hot 48 MiB 3D V-Cache bench (14T + CCD0-6T, 10 iters after warmup).
    for (int it = 0; it < 2; ++it) {
        (void)co.score_exact_sync(q, w, buf.data(), kVcacheRows, kTopK, nullptr, 0, out_idx.data(), out_sc.data());
    }
    constexpr int kHotIters = 10;
    const auto h0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kHotIters; ++it) {
        (void)co.score_exact_sync(q, w, buf.data(), kVcacheRows, kTopK, nullptr, 0, out_idx.data(), out_sc.data());
    }
    const auto h1 = std::chrono::steady_clock::now();
    const double hot_ms = std::chrono::duration<double, std::milli>(h1 - h0).count() / kHotIters;
    const double hot_bytes = static_cast<double>(kVcacheRows) * static_cast<double>(dc::kIdxKRowBytesI4);
    const double hot_gbs = (hot_bytes / (hot_ms * 1.0e-3)) / 1.0e9;

    co.stop();

    dc::DualCcdVcacheCoIndexer co6(6, /*pin_threads=*/true);
    co6.start();
    for (int it = 0; it < 2; ++it) {
        (void)co6.score_exact_sync(q, w, buf.data(), kVcacheRows, kTopK, nullptr, 0, out_idx.data(), out_sc.data());
    }
    const auto c6_0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kHotIters; ++it) {
        (void)co6.score_exact_sync(q, w, buf.data(), kVcacheRows, kTopK, nullptr, 0, out_idx.data(), out_sc.data());
    }
    const double hot6_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c6_0).count() / kHotIters;
    const double hot6_gbs = (hot_bytes / (hot6_ms * 1.0e-3)) / 1.0e9;
    co6.stop();

    std::printf("[DualCCD 7950X3D Bench] Cold DDR5 (288 MiB, 14T): %.3f ms (%.2f GB/s) | "
                "Warm 48 MiB (14T): %.3f ms (%.2f GB/s) | Warm 48 MiB (6T): %.3f ms (%.2f GB/s)\n",
                cold_ms, cold_gbs, hot_ms, hot_gbs, hot6_ms, hot6_gbs);
}
#endif

} // namespace

int main() {
    test_registry_and_hsr_gate();
    test_hsr_outer_loop_e2e();
    test_dualccd_partition_and_0ulp_parity();
    test_dualccd_mailbox_stress_and_adversarial_fn0();
#if !defined(__SANITIZE_ADDRESS__)
    bench_dualccd_ddr5_bandwidth();
#endif

    std::printf("[test_w98_hsr_outer_loop_dualccd_coindex_cpu] %d/%d checks passed (%d failed)\n",
                g_checks - g_failures, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
