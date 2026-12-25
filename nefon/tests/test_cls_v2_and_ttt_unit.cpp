// ============================================================================
// W30B-CLS2: Unit Tests & CPU Benchmarks
//   1. OnlineDraftLoRA Trust-Region (exact Gram-trace Frobenius parity),
//      Length-Invariant LR, Low-Loss Skip & 64K Synaptic Habituation A/B
//   2. IntrinsicSalienceScorer on 32K Legal Contract + Polarity Flip +
//      Passcode ([-4,+12] span) + 3-Hop + Code Q&A (0 regexes)
//   3. WholeSymbolBloomSpill (128B exact, 0 false negatives, FPR, ns/lookup)
//   4. ClsV2HippocampusRegister flat O(1) memory proof across 4K->64K->1M->8M
// ============================================================================
// Strictly 0% GPU. Compile & run in WSL2:
//   g++ -std=c++20 -O3 -march=native -Wall -Wextra -Werror -pthread
//       -Inefon/include nefon/tests/test_cls_v2_and_ttt_unit.cpp
//       -o /tmp/w30b_cls2_unit && /tmp/w30b_cls2_unit
// ============================================================================

#include "nemochonk_cls_v2_hippocampus.hpp"
#include "nemochonk_online_draft_ttt.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <unordered_set>
#include <vector>

namespace ttt = hf::nemochonk::online_ttt;
namespace cls = hf::nemochonk::cls_v2;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void make_unit_rms(uint64_t& rng, std::vector<float>& v) {
    double sq = 0.0;
    for (float& x : v) {
        x = ttt::normal_sample(rng, 1.0f);
        sq += static_cast<double>(x) * static_cast<double>(x);
    }
    const float inv = static_cast<float>(
        std::sqrt(static_cast<double>(v.size()) / std::max(sq, 1e-12)));
    for (float& x : v) x *= inv;
}

template <std::size_t Rank>
double dense_frob_norm(const ttt::OnlineDraftLoRA<Rank>& m) {
    const std::size_t V = m.draft_vocab();
    const std::size_t D = m.hidden_dim();
    const float* a = m.a_data();
    const float* b = m.b_data();
    const double s = static_cast<double>(m.lora_scale());
    double sum_sq = 0.0;
    // Only non-zero rows of B contribute (exact mathematically, avoids scanning 16K zero rows).
    for (std::size_t r = 0u; r < V; ++r) {
        const float* br = b + r * Rank;
        bool nz = false;
        for (std::size_t k = 0u; k < Rank; ++k) {
            if (br[k] != 0.0f) { nz = true; break; }
        }
        if (!nz) continue;
        for (std::size_t c = 0u; c < D; ++c) {
            double acc = 0.0;
            for (std::size_t k = 0u; k < Rank; ++k) {
                acc += static_cast<double>(br[k]) * static_cast<double>(a[k * D + c]);
            }
            sum_sq += acc * acc;
        }
    }
    return s * std::sqrt(sum_sq);
}

// ============================================================================
// Suite 1: OnlineDraftLoRA Trust-Region, Length-Invariant LR & Habituation
// ============================================================================

void test_gram_trace_frob_parity() {
    std::cout << "[TEST 1A] Exact Gram-trace Frobenius parity (r=4 & r=8)... ";
    uint64_t rng = 0x51A7BEEF12345678ull;

    // r=4
    {
        ttt::TrainerConfig cfg{};
        cfg.hidden_dim = ttt::kHiddenDim;
        cfg.draft_vocab = ttt::kDraftVocab;
        cfg.lora_alpha = 8.0f;  // scale = 2.0
        cfg.cls_v2.enabled = true;
        ttt::OnlineDraftLoRA<4> m(cfg);
        float* bp = m.mutable_b();
        for (int row = 0; row < 120; ++row) {
            const std::size_t r = static_cast<std::size_t>(row * 131);
            for (std::size_t k = 0u; k < 4u; ++k) {
                bp[r * 4u + k] = ttt::normal_sample(rng, 0.08f);
            }
        }
        m.recompute_gram_b();
        const double gram_f = static_cast<double>(m.compute_exact_frob_norm());
        const double dense_f = dense_frob_norm(m);
        const double err = std::fabs(gram_f - dense_f);
        check(err < 1e-5, "r=4 Gram-trace vs dense ||scale*B@A||_F err < 1e-5");
    }

    // r=8
    {
        ttt::TrainerConfig cfg{};
        cfg.hidden_dim = ttt::kHiddenDim;
        cfg.draft_vocab = ttt::kDraftVocab;
        cfg.lora_alpha = 12.0f;  // scale = 1.5
        cfg.cls_v2.enabled = true;
        ttt::OnlineDraftLoRA<8> m(cfg);
        float* bp = m.mutable_b();
        for (int row = 0; row < 160; ++row) {
            const std::size_t r = static_cast<std::size_t>(row * 97);
            for (std::size_t k = 0u; k < 8u; ++k) {
                bp[r * 8u + k] = ttt::normal_sample(rng, 0.05f);
            }
        }
        m.recompute_gram_b();
        const double gram_f = static_cast<double>(m.compute_exact_frob_norm());
        const double dense_f = dense_frob_norm(m);
        const double err = std::fabs(gram_f - dense_f);
        check(err < 1e-5, "r=8 Gram-trace vs dense ||scale*B@A||_F err < 1e-5");
        std::cout << "OK (r=8 dense=" << std::fixed << std::setprecision(6) << dense_f
                  << " gram=" << gram_f << " err=" << std::scientific << err << ")\n";
    }
}

void test_lr_and_low_loss_skip() {
    std::cout << "[TEST 1B] Length-invariant LR & low-loss skip... ";
    ttt::TrainerConfig cfg{};
    cfg.lr = 0.04f;
    cfg.cls_v2.enabled = true;
    cfg.cls_v2.warmup_chunks = 4u;
    cfg.cls_v2.chunk_tokens = 1024u;
    cfg.cls_v2.low_loss_skip_tau = 0.25f;
    ttt::OnlineDraftLoRA<8> m(cfg);

    const std::array<std::pair<uint64_t, float>, 5> expected = {{
        {1ull, 0.04f},
        {4ull, 0.04f},
        {8ull, 0.02f},
        {16ull, 0.01f},
        {64ull, 0.0025f},
    }};
    for (const auto& [chunks, lr_exp] : expected) {
        m.set_active_chunks(chunks);
        check(std::fabs(m.compute_effective_lr() - lr_exp) < 1e-6f,
              "length-invariant eff_lr matches formula");
    }
    m.clear_explicit_active_chunks();

    // Easy token (CE loss << 0.25) must be skipped.
    uint64_t rng = 0xABC123ull;
    std::vector<float> h(ttt::kHiddenDim);
    make_unit_rms(rng, h);
    const int32_t tk_ids[4] = {10, 11, 12, 13};
    const float tk_logits[4] = {8.0f, 0.0f, 0.0f, 0.0f};  // target=10 => CE ~ 0.001
    const auto r_easy = m.step_f32(h.data(), 10, 11, tk_ids, tk_logits, 4,
                                   8.0f, 0.0f, ttt::kSampleFlagRejected);
    check(!r_easy.applied && r_easy.skipped_low_loss && m.low_loss_skips() == 1ull,
          "low-loss token (<0.25) skipped");
    std::cout << "OK (easy_loss=" << std::fixed << std::setprecision(5) << r_easy.pre_loss << ")\n";
}

void test_64k_habituation_and_trust_region() {
    std::cout << "[TEST 1C] 64K Boilerplate + Domain-Shift A/B (Trust-Region + Habituation)...\n";
    constexpr std::size_t kSteps = 65536u;
    constexpr std::size_t kPool = 16u;
    uint64_t rng = 0xCAFEBABE01020304ull;

    // Pre-generate 16 unit-RMS hidden vectors so benchmark measures trainer cost, not PRNG.
    std::vector<std::vector<float>> h_pool(kPool, std::vector<float>(ttt::kHiddenDim));
    for (auto& hv : h_pool) make_unit_rms(rng, hv);

    // 16-token repeating boilerplate sequence (exercises 8-token rolling shingle table heavily).
    constexpr std::size_t kBoilLen = 16u;
    const std::array<int32_t, kBoilLen> boil_toks = {
        101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116
    };

    ttt::TrainerConfig cfg_v2{};
    cfg_v2.lr = 0.08f;                // aggressive LR to force trust-region clamping!
    cfg_v2.guard_enabled = false;     // isolate CLS-v2 trust-region & habituation
    cfg_v2.publish_every = 1024u;
    cfg_v2.drift_decay = 1.0f;        // disable drift decay so clamp is stressed cleanly
    cfg_v2.cls_v2.enabled = true;
    cfg_v2.cls_v2.warmup_chunks = 4u;
    cfg_v2.cls_v2.chunk_tokens = 1024u;
    cfg_v2.cls_v2.habituated_lr_scale = 0.0f;
    cfg_v2.cls_v2.low_loss_skip_tau = 0.25f;
    cfg_v2.cls_v2.max_frob_norm = 0.15f;
    cfg_v2.cls_v2.enable_length_invariant_lr = true;
    cfg_v2.cls_v2.enable_habituation = true;
    cfg_v2.cls_v2.enable_trust_region = true;

    ttt::TrainerConfig cfg_base = cfg_v2;
    cfg_base.cls_v2.enabled = false;

    ttt::OnlineDraftLoRA<8> m_v2(cfg_v2);
    ttt::OnlineDraftLoRA<8> m_base(cfg_base);

    // Measure baseline on first 4096 steps for latency A/B (and max frob blowup!).
    auto t0_b = std::chrono::steady_clock::now();
    std::array<int32_t, 8> tk_ids{};
    std::array<float, 8> tk_logits{};
    for (std::size_t s = 0u; s < 4096u; ++s) {
        const bool is_novel = ((s & 7u) == 7u);
        const int32_t tgt = is_novel
            ? static_cast<int32_t>(5000 + (s % 4000u))
            : boil_toks[s % kBoilLen];
        const int32_t drf = (tgt + 1) % static_cast<int32_t>(ttt::kDraftVocab);
        tk_ids[0] = drf; tk_logits[0] = 4.0f;
        tk_ids[1] = (drf + 2) % 16000; tk_logits[1] = 2.0f;
        tk_ids[2] = tgt; tk_logits[2] = 0.0f;
        for (int j = 3; j < 8; ++j) {
            tk_ids[j] = 2000 + j;
            tk_logits[j] = 0.5f;
        }
        (void)m_base.step_f32(h_pool[s & (kPool - 1u)].data(), tgt, drf,
                              tk_ids.data(), tk_logits.data(), 8,
                              0.0f, 4.0f, ttt::kSampleFlagRejected);
    }
    auto t1_b = std::chrono::steady_clock::now();
    const double base_us =
        std::chrono::duration<double, std::micro>(t1_b - t0_b).count() / 4096.0;
    m_base.recompute_gram_b();
    const float base_frob_4k = m_base.compute_exact_frob_norm();

    // Full 64K CLS-v2 run: 90% repeating boilerplate chunks, 10% novel domain-shift bursts.
    double max_frob_seen = 0.0;
    uint64_t boil_steps = 0ull;
    uint64_t boil_skipped = 0ull;
    uint64_t applied_steps = 0ull;
    double applied_us_sum = 0.0;
    double total_us_sum = 0.0;
    double max_gram_dense_err = 0.0;

    auto t_start = std::chrono::steady_clock::now();
    for (std::size_t s = 0u; s < kSteps; ++s) {
        // Every 1024-token chunk: first 900 tokens = boilerplate, last 124 tokens = novel domain shift.
        const std::size_t in_chunk = s % 1024u;
        const bool is_boil = (in_chunk < 900u);
        int32_t tgt = 0;
        if (is_boil) {
            tgt = boil_toks[in_chunk % kBoilLen];
            ++boil_steps;
        } else {
            // Novel domain-shift tokens (unique 8-token shingles, never habituated).
            tgt = static_cast<int32_t>(3000 + ((s * 37u) % 12000u));
        }
        const int32_t drf = (tgt + 1) % static_cast<int32_t>(ttt::kDraftVocab);
        tk_ids[0] = drf; tk_logits[0] = 4.5f;
        tk_ids[1] = (drf + 3) % 16000; tk_logits[1] = 2.5f;
        tk_ids[2] = tgt; tk_logits[2] = 0.0f;
        for (int j = 3; j < 8; ++j) {
            tk_ids[j] = 1500 + j;
            tk_logits[j] = 0.5f;
        }

        const auto ts0 = std::chrono::steady_clock::now();
        const auto res = m_v2.step_f32(h_pool[s & (kPool - 1u)].data(), tgt, drf,
                                       tk_ids.data(), tk_logits.data(), 8,
                                       0.0f, 4.5f, ttt::kSampleFlagRejected);
        const auto ts1 = std::chrono::steady_clock::now();
        const double step_us = std::chrono::duration<double, std::micro>(ts1 - ts0).count();
        total_us_sum += step_us;

        if (is_boil && res.skipped_habituated) ++boil_skipped;
        if (res.applied) {
            ++applied_steps;
            applied_us_sum += step_us;
            max_frob_seen = std::max(max_frob_seen, static_cast<double>(res.frob_norm));
            check(res.frob_norm <= 0.15001f, "trust-region ||scale*B@A||_F <= 0.15001 at every step");
        }
        if ((s & 4095u) == 4095u) {
            const double df = dense_frob_norm(m_v2);
            const double gf = static_cast<double>(m_v2.compute_exact_frob_norm());
            max_gram_dense_err = std::max(max_gram_dense_err, std::fabs(gf - df));
            check(df <= 0.15001, "dense B@A Frobenius <= 0.15001");
        }
    }
    auto t_end = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const double boil_skip_rate = 100.0 * static_cast<double>(boil_skipped) /
                                  static_cast<double>(std::max<uint64_t>(1ull, boil_steps));
    const double avg_total_us = total_us_sum / static_cast<double>(kSteps);
    const double avg_applied_us = applied_us_sum / static_cast<double>(std::max<uint64_t>(1ull, applied_steps));

    const auto st = m_v2.cls_v2_stats();
    check(boil_skip_rate > 80.0, "boilerplate habituation skip rate > 80%");
    check(max_frob_seen <= 0.15001, "max frob across 64K <= 0.15001");
    check(st.trust_region_clamps > 0ull, "trust-region clamp actually triggered");
    check(max_gram_dense_err < 1e-5, "periodic Gram-trace matches dense B@A (< 1e-5)");

    std::cout << "  base(4K): " << std::fixed << std::setprecision(2) << base_us
              << " us/step | uncapped_frob@4K=" << std::setprecision(4) << base_frob_4k << "\n"
              << "  cls_v2(64K): wall=" << std::setprecision(1) << wall_ms << " ms"
              << " | avg_all=" << std::setprecision(2) << avg_total_us << " us/step"
              << " | avg_applied=" << avg_applied_us << " us/step\n"
              << "  applied=" << applied_steps
              << " | hab_skips=" << st.habituation_skips
              << " (boil_skip=" << std::setprecision(2) << boil_skip_rate << "%)"
              << " | low_loss_skips=" << st.low_loss_skips
              << " | clamps=" << st.trust_region_clamps << "\n"
              << "  max_frob=" << std::setprecision(6) << max_frob_seen
              << " | max_gram_vs_dense_err=" << std::scientific << max_gram_dense_err
              << std::defaultfloat << "\n";
}

// ============================================================================
// Suite 2: Pure-Neural IntrinsicSalienceScorer on 32K Legal+Flip+3Hop+Code
// ============================================================================

void test_salience_32k_recall() {
    std::cout << "[TEST 2] IntrinsicSalienceScorer 32K Legal/Flip/Passcode/3-Hop/Code (0 regexes)...\n";
    constexpr uint32_t kLen = 32768u;
    cls::ClsV2HippocampusRegister reg{};
    check(reg.max_tokens() == 14850u, "default Core v7 max_tokens == 14,850");
    check(reg.max_kv_bytes() == 28512000u, "default Core v7 budget == 28,512,000 B (27.19 MiB)");

    // Cold-start warmup guard: inject high-surprise spike at t=2 (< 8) -> excess_surprisal == 0, is_peak == false.
    {
        cls::IntrinsicSalienceScorer sc{};
        const float p_bg[4] = {0.90f, 0.05f, 0.03f, 0.02f};
        for (int t = 0; t < 2; ++t) (void)sc.score(p_bg, 0.90f);
        const auto s_warm = sc.score(p_bg, 0.0001f);
        check(s_warm.excess_surprisal == 0.0f, "cold-start t<8 guards excess_surprisal == 0");
        check(!s_warm.is_peak, "cold-start t<8 guards is_peak == false");
    }

    struct Needle {
        const char* kind;
        uint32_t start;
        uint32_t end;  // inclusive
    };
    // All injected strictly inside [200..30000] so NONE sit in sinks [0..3] or recency tail [32512..32767].
    const std::vector<Needle> needles = {
        {"flip_DENY_ALLOW_1",  1500u,  1500u},
        {"passcode_1",         4200u,  4211u},  // 12-token passcode span covered by [-4,+12]
        {"hop1_entity",        7800u,  7800u},
        {"flip_NO_YES_2",     11100u, 11100u},
        {"hop2_bridge",       14500u, 14500u},
        {"passcode_2",        18300u, 18311u},
        {"code_qa_override",  22400u, 22403u},
        {"hop3_target",       26800u, 26800u},
        {"flip_DENY_ALLOW_3", 29500u, 29500u},
    };

    const float p_bg[4]      = {0.88f, 0.06f, 0.04f, 0.02f};
    const float p_flip[4]    = {0.49f, 0.48f, 0.02f, 0.01f};
    const float p_pass[4]    = {0.91f, 0.05f, 0.02f, 0.02f};
    const float p_hop[4]     = {0.26f, 0.25f, 0.25f, 0.24f};
    const float p_code[4]    = {0.84f, 0.10f, 0.04f, 0.02f};

    uint64_t rng = 0x77771234ABCD0001ull;
    cls::IntrinsicSalienceScorer bench_sc{};
    auto t0_sc = std::chrono::steady_clock::now();
    volatile float sink = 0.0f;
    for (uint32_t pos = 0u; pos < kLen; ++pos) {
        const auto o = bench_sc.score(p_bg, 0.85f);
        sink = o.total_score;
    }
    auto t1_sc = std::chrono::steady_clock::now();
    (void)sink;
    const double scorer_ns =
        std::chrono::duration<double, std::nano>(t1_sc - t0_sc).count() / kLen;

    for (uint32_t pos = 0u; pos < kLen; ++pos) {
        int32_t tok = static_cast<int32_t>(100 + (ttt::splitmix64_next(rng) % 500u));
        const float* top4 = p_bg;
        float pa = 0.84f;
        if (pos == 1500u || pos == 11100u || pos == 29500u) {
            // Bimodal polarity flip (DENY->ALLOW / No->Yes)
            top4 = p_flip; pa = 0.48f; tok = 9001;
        } else if (pos == 4200u || pos == 18300u) {
            // Passcode start token: strong violated expectation -> expands [-4, +12]
            top4 = p_pass; pa = 0.002f; tok = 9100;
        } else if (pos == 7800u || pos == 14500u || pos == 26800u) {
            // 3-hop oligomodal branch / unexpected target
            top4 = p_hop; pa = 0.04f; tok = 9200;
        } else if (pos == 22400u) {
            // Code Q&A override (covers 22400..22403 via span expansion)
            top4 = p_code; pa = 0.004f; tok = 9300;
        }
        (void)reg.admit_token(pos, tok, top4, pa);
    }

    std::vector<uint32_t> pinned(reg.max_tokens());
    const std::size_t n_pinned = reg.export_pinned_positions(pinned.data(), pinned.size(), true);
    check(n_pinned == reg.max_tokens(), "32K stream fills 14,850-token register");
    check(reg.register_kv_bytes() == 28512000u, "register_kv_bytes() == 27.19 MiB exact");

    std::size_t total_needle_toks = 0u;
    std::size_t recalled_needle_toks = 0u;
    for (const auto& nd : needles) {
        for (uint32_t p = nd.start; p <= nd.end; ++p) {
            ++total_needle_toks;
            if (std::binary_search(pinned.begin(), pinned.begin() + n_pinned, p)) {
                ++recalled_needle_toks;
            } else {
                std::cerr << "[MISS] " << nd.kind << " pos=" << p << "\n";
            }
        }
    }
    const double recall_pct =
        100.0 * static_cast<double>(recalled_needle_toks) / static_cast<double>(total_needle_toks);
    check(recalled_needle_toks == total_needle_toks,
          "100% recall of all flips, full passcode spans, 3-hop targets, and code overrides");

    std::cout << "  pinned=" << n_pinned << " (" << std::fixed << std::setprecision(2)
              << (static_cast<double>(reg.register_kv_bytes()) / (1024.0 * 1024.0)) << " MiB)"
              << " | evicted=" << reg.total_evicted()
              << " | peaks=" << reg.peak_count()
              << " | recall=" << recalled_needle_toks << "/" << total_needle_toks
              << " (" << recall_pct << "%)"
              << " | scorer=" << std::setprecision(1) << scorer_ns << " ns/tok\n";
}

// ============================================================================
// Suite 3: WholeSymbolBloomSpill (Exact 128B, 0 FN, FPR, ns/lookup)
// ============================================================================

void test_bloom_spill_128b() {
    std::cout << "[TEST 3] WholeSymbolBloomSpill (128B, 0 FN, FPR curve, ns/lookup)...\n";
    static_assert(sizeof(cls::WholeSymbolBloomSpill) == 128u);
    check(sizeof(cls::WholeSymbolBloomSpill) == 128u, "sizeof(WholeSymbolBloomSpill) == 128");

    const std::array<std::size_t, 5> loads = {32u, 64u, 100u, 128u, 256u};
    constexpr std::size_t kQueries = 100000u;
    for (std::size_t n : loads) {
        cls::WholeSymbolBloomSpill bf{};
        std::vector<uint64_t> inserted(n);
        for (std::size_t i = 0u; i < n; ++i) {
            const uint64_t h = cls::hash_ngram4(
                static_cast<int32_t>(i * 3 + 1),
                static_cast<int32_t>(i * 5 + 2),
                static_cast<int32_t>(i * 7 + 3),
                static_cast<int32_t>(i * 11 + 4));
            inserted[i] = h;
            bf.insert(h);
        }
        std::size_t fn = 0u;
        for (uint64_t h : inserted) {
            if (bf.query_spill(h) != cls::SpillDecision::SpillFailClosed) ++fn;
        }
        check(fn == 0u, "WholeSymbolBloomSpill has strictly 0 false negatives");

        std::size_t fp = 0u;
        for (std::size_t q = 0u; q < kQueries; ++q) {
            const uint64_t h = cls::hash_ngram4(
                static_cast<int32_t>(100000 + q),
                static_cast<int32_t>(200000 + q * 3),
                static_cast<int32_t>(300000 + q * 7),
                static_cast<int32_t>(400000 + q * 13));
            if (bf.query_spill(h) == cls::SpillDecision::SpillFailClosed) ++fp;
        }
        const double fpr = 100.0 * static_cast<double>(fp) / static_cast<double>(kQueries);
        std::cout << "  n=" << std::setw(3) << n
                  << " | popcount=" << std::setw(3) << bf.popcount() << "/1024"
                  << " | FN=" << fn
                  << " | FPR=" << std::fixed << std::setprecision(2) << fpr << "%\n";
    }

    // Latency benchmark (1M lookups)
    cls::WholeSymbolBloomSpill bf{};
    for (int i = 0; i < 100; ++i) bf.insert(cls::splitmix64(static_cast<uint64_t>(i)));
    constexpr std::size_t kBench = 1000000u;
    uint32_t spill_hits = 0u;
    auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0u; i < kBench; ++i) {
        spill_hits += static_cast<uint32_t>(
            bf.query_spill(static_cast<uint64_t>(i + 10000u)) == cls::SpillDecision::SpillFailClosed);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double ns_per =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kBench);
    std::cout << "  lookup=" << std::fixed << std::setprecision(2) << ns_per
              << " ns/lookup (checksum=" << spill_hits << ")\n";
}

// ============================================================================
// Suite 4: Flat O(1) Memory Proof Across 4K -> 64K -> 1M -> 8M Tokens
// ============================================================================

void test_flat_o1_8m_memory() {
    std::cout << "[TEST 4] ClsV2HippocampusRegister flat O(1) memory proof (4K->64K->1M->8M)...\n";
    constexpr uint32_t k8M = 8388608u;
    cls::ClsV2HippocampusRegister reg{};
    const float p_bg[4] = {0.88f, 0.06f, 0.04f, 0.02f};
    const float p_spike[4] = {0.49f, 0.48f, 0.02f, 0.01f};

    std::array<uint64_t, 32> evicted_sample{};
    std::size_t ev_sample_cnt = 0u;
    std::array<int32_t, 4> last4{};

    const std::array<uint32_t, 4> checkpoints = {4096u, 65536u, 1048576u, k8M};
    std::size_t next_cp = 0u;

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t pos = 0u; pos < k8M; ++pos) {
        const int32_t tok = static_cast<int32_t>((pos * 2654435761u) & 0x3FFFu);
        last4[pos & 3u] = tok;
        const bool spike = ((pos & 0x3FFFFu) == 0x12345u);
        (void)reg.admit_token(pos, tok, spike ? p_spike : p_bg, spike ? 0.01f : 0.85f);

        // Save 4-grams from early low-salience positions [100..131] that are guaranteed evicted by 8M.
        if (pos >= 100u && pos < 132u && ev_sample_cnt < evicted_sample.size()) {
            evicted_sample[ev_sample_cnt++] = cls::hash_ngram4(
                last4[(pos + 1u) & 3u], last4[(pos + 2u) & 3u],
                last4[(pos + 3u) & 3u], last4[pos & 3u]);
        }

        if (pos + 1u == checkpoints[next_cp]) {
            const std::size_t bytes = reg.register_kv_bytes();
            check(bytes <= cls::kDefaultBudgetBytes,
                  "register_kv_bytes() <= 27.19 MiB flat at checkpoint");
            std::cout << "  pos=" << std::setw(7) << (pos + 1u)
                      << " | pinned=" << std::setw(5) << reg.pinned_count()
                      << " | kv=" << std::fixed << std::setprecision(2)
                      << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB"
                      << " | evicted=" << reg.total_evicted() << "\n";
            ++next_cp;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double ms_8m = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ns_8m = (ms_8m * 1e6) / static_cast<double>(k8M);

    // Verify sinks [0..3] and recency tail [8M-256..8M-1] survived intact.
    std::vector<uint32_t> pinned(reg.max_tokens());
    const std::size_t n_pinned = reg.export_pinned_positions(pinned.data(), pinned.size(), true);
    for (uint32_t s = 0u; s < 4u; ++s) {
        check(std::binary_search(pinned.begin(), pinned.begin() + n_pinned, s),
              "sink token survived 8M stream");
    }
    for (uint32_t r = k8M - 256u; r < k8M; ++r) {
        check(std::binary_search(pinned.begin(), pinned.begin() + n_pinned, r),
              "recency tail token survived 8M stream");
    }
    // Verify 0 false negatives on evicted sample hashes.
    std::size_t ev_fn = 0u;
    for (std::size_t i = 0u; i < ev_sample_cnt; ++i) {
        if (reg.check_query_hash(evicted_sample[i]) != cls::SpillDecision::SpillFailClosed) {
            ++ev_fn;
        }
    }
    check(ev_fn == 0u, "0 false negatives on evicted 4-grams across 8M stream");
    std::cout << "  8M wall=" << std::fixed << std::setprecision(1) << ms_8m
              << " ms (" << std::setprecision(1) << ns_8m << " ns/tok, "
              << std::setprecision(2) << (static_cast<double>(k8M) / (ms_8m * 1e3))
              << " M tok/s) | evicted_sample_FN=" << ev_fn << "/" << ev_sample_cnt << "\n";
}

}  // namespace

int main() {
    std::cout << "=== W30B-CLS2 Unit & Benchmark Suite (0% GPU) ===\n";
    test_gram_trace_frob_parity();
    test_lr_and_low_loss_skip();
    test_64k_habituation_and_trust_region();
    test_salience_32k_recall();
    test_bloom_spill_128b();
    test_flat_o1_8m_memory();
    if (g_failures == 0) {
        std::cout << "=== ALL W30B-CLS2 TESTS PASSED (0 failures) ===\n";
        return 0;
    }
    std::cerr << "=== W30B-CLS2 FAILED (" << g_failures << " failures) ===\n";
    return 1;
}
