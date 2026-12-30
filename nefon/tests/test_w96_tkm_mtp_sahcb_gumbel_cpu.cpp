// Wave-96 T3 CPU Verification Suite (ASan + UBSan clean, 0% GPU)
// Tests:
//   1. Settings registry: 4 new flags, 0 duplicates, all default OFF ("0" / "0.0").
//   2. TKM-MTP: {p-1, p} 1-offset expansion, causality (< T), dedup, <= 2048 mirror budget,
//      -0.625 MiB net VRAM accounting, TKM-STR OOV needle recovery on 512K..8M spans.
//   3. SA-HCB: CompactTokenSAM exact catch at 1.5x cycle (P in [6..1024]), SimHash-64
//      paraphrased 200-char prose loop catch, 0 false positives on advancing math/tables/C++ loops,
//      JL-64 cosine recurrence (3072 -> 64), and exact [t_loop_start + P, t_cur - 16) span mask.
//   4. Smooth alpha_h(T) Gumbel-tail scaling: exact 1.0 for T <= 65536, monotonic at
//      512K / 1M / 4M / 8M, strict clamp <= 1.45, non-finite fail-closed, exact 39/128 mask,
//      and HL >= 1000 prefill beta-deadzone guard.

#include "nemochonk_dsa_gumbel_scale.hpp"
#include "nemochonk_sa_hcb_antiloop.hpp"
#include "nemochonk_tkm_mtp.hpp"
#include "settings_registry.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

bool approx_eq(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

std::vector<float> parse_csv_floats(const char* csv) {
    std::vector<float> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        out.push_back(std::strtof(item.c_str(), nullptr));
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. Settings Registry
// ---------------------------------------------------------------------------
void test_settings_registry() {
    const auto& specs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dup_count = 0;
    for (const auto& s : specs) {
        if (!seen.insert(s.name).second) ++dup_count;
    }
    check(dup_count == 0, "settings_registry has 0 duplicate names");

    const char* flag_names[4] = {
        "NEFON_MTP_TKM_MIRROR",
        "NEFON_SA_HCB_ANTILOOP",
        "NEFON_DSA_GUMBEL_ALPHA_SCALE",
        "NEFON_DSA_GUMBEL_BETA",
    };
    const char* expected_defs[4] = {"0", "0", "0", "0.0"};
    for (int i = 0; i < 4; ++i) {
        const auto* spec = hf::settings::find_spec(flag_names[i]);
        check(spec != nullptr, "new Wave-96 T3 setting registered");
        if (spec) {
            check(std::strcmp(spec->default_value, expected_defs[i]) == 0,
                  "new Wave-96 T3 setting defaults OFF");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. TKM-MTP
// ---------------------------------------------------------------------------
void test_tkm_mtp() {
    using namespace hf::nemochonk::tkm_mtp;

    // VRAM accounting: -1,152 KiB freed + 512 KiB mirror KV = -640 KiB (-0.625 MiB) net saved.
    const auto acct = compute_tkm_vram_accounting();
    check(acct.idx_k_freed_bytes == 1179648ULL, "DIG-16K INT4 IdxK freed == 1,152 KiB (1.125 MiB)");
    check(acct.mirror_kv_bytes == 524288ULL, "mirror KV == 512 KiB");
    check(acct.mirror_pos_bytes == 8192ULL, "mirror pos == 8 KiB");
    check(acct.net_saved_kv_only_bytes == 655360LL, "net VRAM saved (KV vs IdxK) == +640 KiB (+0.625 MiB)");
    check(acct.net_saved_incl_pos_bytes == 647168LL, "net VRAM saved (incl 8 KiB pos) == +632 KiB");

    // Eligibility fail-closed checks.
    TkmMtpConfig cfg{};
    check(!cfg.eligible(false, true, true, 256), "TKM-MTP disabled by default");
    cfg.enabled = true;
    check(cfg.eligible(false, true, true, 256), "TKM-MTP eligible when enabled + K4V2 + non-batch-slab");
    check(!cfg.eligible(true, true, true, 256), "TKM-MTP fail-closed in batch_slab_mode");
    check(!cfg.eligible(false, false, true, 256), "TKM-MTP fail-closed without MTP");
    check(!cfg.eligible(false, true, false, 256), "TKM-MTP fail-closed on non-K4V2");
    check(!cfg.eligible(false, true, true, 512), "TKM-MTP fail-closed on wrong row_bytes");

    // Edge cases: empty & short sequences.
    TkmMtpMirrorPlan plan{};
    check(build_tkm_mirror_indices(nullptr, 0, 0, plan) && plan.total_rows == 0,
          "empty seq_len produces 0 rows");
    check(build_tkm_mirror_indices(nullptr, 0, 500, plan) && plan.total_rows == 500 &&
              plan.sink_count == 256 && plan.local_count == 244 && plan.long_range_count == 0,
          "short seq_len=500 covers [0..499] with 0 long-range");
    check(build_tkm_mirror_indices(nullptr, 0, 1024, plan) && plan.total_rows == 1024 &&
              plan.sink_count == 256 && plan.local_count == 768 && plan.long_range_count == 0,
          "seq_len=1024 fills exact sink+local");

    // Exact 1-offset {p-1, p} expansion, boundary dedup, causality (< T), and OOB rejection at 512K.
    const int32_t seq_512k = 524288;
    const std::vector<int32_t> hits = {
        -5, 0, 100, 255,             // OOB / inside sink -> ignored
        256,                         // boundary: p-1=255 already in sink -> only 256 added
        188547, 188548,              // adjacent: {188546, 188547, 188548} deduped to 3 rows
        188547,                      // duplicate -> ignored
        seq_512k - 769,              // right before local window -> {seq-770, seq-769}
        seq_512k - 768,              // inside local window -> ignored
        seq_512k, seq_512k + 999,    // non-causal / OOB -> ignored
    };
    check(build_tkm_mirror_indices(hits.data(), static_cast<int>(hits.size()), seq_512k, plan),
          "512K mirror plan valid");
    check(plan.sink_count == 256 && plan.local_count == 768, "512K sink=256 and local=768");
    check(plan.long_range_count == 6,
          "exact deduped {p-1,p} count == 6 ({256, 188546, 188547, 188548, seq-770, seq-769})");
    check(plan.contains_pos(255) && plan.contains_pos(256) &&
              plan.contains_pos(188546) && plan.contains_pos(188547) && plan.contains_pos(188548) &&
              plan.contains_pos(seq_512k - 770) && plan.contains_pos(seq_512k - 769) &&
              plan.contains_pos(seq_512k - 1) && !plan.contains_pos(seq_512k),
          "512K plan contains exact {p-1,p} pairs and stays strictly causal");

    // Budget cap: 900 distinct spaced long-range trunk positions -> capped to exact 1024 LR, 2048 total.
    const int32_t seq_8m = 8388608;
    std::vector<int32_t> many_hits;
    for (int i = 0; i < 900; ++i) {
        many_hits.push_back(10000 + i * 5000);
    }
    check(build_tkm_mirror_indices(many_hits.data(), static_cast<int>(many_hits.size()), seq_8m, plan),
          "8M budget-capped mirror plan valid");
    check(plan.long_range_count == kLongRangeBudget, "8M long-range strictly capped at 1024");
    check(plan.total_rows == kTotalMirrorRows, "8M total rows == 2048");
    check(plan.contains_pos(10000 + 511 * 5000 - 1) && plan.contains_pos(10000 + 511 * 5000),
          "512th priority hit pair {p-1,p} included");
    check(!plan.contains_pos(10000 + 512 * 5000), "513th hit excluded by 1024 LR budget");

    // Reserved draft tail check (2048 - 8 = 2040).
    check(build_tkm_mirror_indices(many_hits.data(), static_cast<int>(many_hits.size()), seq_8m, plan,
                                   kTotalMirrorRows - kMaxReservedDraftTail),
          "reserved-tail mirror plan valid");
    check(plan.total_rows <= kTotalMirrorRows - kMaxReservedDraftTail,
          "reserved-tail mirror plan leaves >= 8 draft slots inside 512 KiB");

    // TKM-STR OOV needle recovery at 512K and 8M positions.
    // Note: allocate 512K + small token buffer directly, and test 8M with sparse vector check.
    std::vector<int64_t> prompt_512k(static_cast<size_t>(seq_512k), 17);
    const int32_t needle_pos = 188547;
    const int64_t oov_tok = 142317; // rare OOV token outside DH16/DH20K
    prompt_512k[needle_pos - 3] = 140001;
    prompt_512k[needle_pos - 2] = 140002;
    prompt_512k[needle_pos - 1] = 140003;
    prompt_512k[needle_pos]     = 140004;
    prompt_512k[needle_pos + 1] = oov_tok;
    // Suffix matches needle's 4-gram ending at needle_pos.
    prompt_512k[seq_512k - 4] = 140001;
    prompt_512k[seq_512k - 3] = 140002;
    prompt_512k[seq_512k - 2] = 140003;
    prompt_512k[seq_512k - 1] = 140004;

    const int32_t topk_needle[1] = {needle_pos};
    check(build_tkm_mirror_indices(topk_needle, 1, seq_512k, plan), "512K needle plan valid");
    int64_t recovered = -1;
    int32_t matched_p = -1;
    int matched_n = 0;
    check(tkm_str_match_mirrored_span(
              prompt_512k.data(), seq_512k, plan.logical_pos, plan.total_rows, 4,
              &recovered, &matched_p) &&
              recovered == oov_tok && matched_p == needle_pos,
          "TKM-STR recovers OOV needle token at 188,547 in 512K context");
    check(!tkm_str_match_mirrored_span(
              prompt_512k.data(), seq_512k, plan.logical_pos, plan.total_rows, 2, &recovered),
          "TKM-STR rejects n_gram_len < 3");
    check(!tkm_str_match_mirrored_span(
              prompt_512k.data(), seq_512k, plan.logical_pos, plan.total_rows, 7, &recovered),
          "TKM-STR rejects n_gram_len > 6");
    check(tkm_str_match_mirrored_span_auto(
              prompt_512k.data(), seq_512k, plan.logical_pos, plan.total_rows,
              &recovered, &matched_p, &matched_n) &&
              recovered == oov_tok && matched_p == needle_pos && matched_n >= 4,
          "TKM-STR auto longest-first recovers OOV needle");

    // Non-mirrored needle must NOT be returned.
    const int32_t other_topk[1] = {300000};
    check(build_tkm_mirror_indices(other_topk, 1, seq_512k, plan), "non-needle plan valid");
    check(!tkm_str_match_mirrored_span(
              prompt_512k.data(), seq_512k, plan.logical_pos, plan.total_rows, 4, &recovered),
          "TKM-STR ignores unmirrored needle positions");

    // Verify 8M causal needle recovery (64 MiB vector, fast even under ASan).
    {
        std::vector<int64_t> prompt_8m(static_cast<size_t>(seq_8m), 23);
        const int32_t p8 = 6120000;
        const int64_t oov8 = 146888;
        for (int k = 0; k < 5; ++k) {
            prompt_8m[static_cast<size_t>(p8 - 4 + k)] = 139000 + k;
            prompt_8m[static_cast<size_t>(seq_8m - 5 + k)] = 139000 + k;
        }
        prompt_8m[static_cast<size_t>(p8 + 1)] = oov8;
        const int32_t tk8[1] = {p8};
        check(build_tkm_mirror_indices(tk8, 1, seq_8m, plan), "8M needle mirror plan valid");
        recovered = -1;
        matched_p = -1;
        check(tkm_str_match_mirrored_span(
                  prompt_8m.data(), seq_8m, plan.logical_pos, plan.total_rows, 5,
                  &recovered, &matched_p) &&
                  recovered == oov8 && matched_p == p8,
              "TKM-STR recovers OOV needle token at 6,120,000 in 8M context");
    }
}

// ---------------------------------------------------------------------------
// 3. SA-HCB 3-Layer Anti-Loop + NoPE-DSA Duplicate-Cycle Span Mask
// ---------------------------------------------------------------------------
void test_sa_hcb() {
    using namespace hf::nemochonk::sa_hcb;

    // Mask bounds unit checks.
    int32_t lo = 0, hi = 0;
    check(compute_dsa_cycle_span_mask(100, 50, 200, lo, hi) && lo == 150 && hi == 184,
          "cycle mask [100+50, 200-16) == [150, 184)");
    check(!compute_dsa_cycle_span_mask(0, 6, 9, lo, hi) && lo == -1 && hi == -1,
          "empty cycle mask for P=6 at 1.5x cycle returns (-1, -1)");
    check(!compute_dsa_cycle_span_mask(-1, 50, 200, lo, hi) && lo == -1 && hi == -1,
          "negative t_loop_start fails closed");
    check(!compute_dsa_cycle_span_mask(10, 0, 200, lo, hi) && lo == -1 && hi == -1,
          "zero period fails closed");

    // Layer 1: CompactTokenSAM exact period detection at 1.5x cycle for P = 6, 16, 50, 256, 1024.
    const int periods[] = {6, 16, 50, 256, 1024};
    for (int P : periods) {
        SaHcbConfig cfg{};
        cfg.enable_simhash = false;
        cfg.enable_jl = false;
        SaHcbDetector det(cfg);
        int trigger_tok = -1;
        SaHcbAction fired{};
        const int target_1p5 = P + (P + 1) / 2;
        for (int t = 0; t < P * 2; ++t) {
            const int32_t tok = 1000 + (t % P);
            const auto act = det.observe(tok, " x", t);
            if (act.triggered) {
                trigger_tok = t + 1;
                fired = act;
                break;
            }
        }
        check(fired.triggered && fired.layer == TriggerLayer::SamExact,
              "Layer 1 CompactTokenSAM triggers on exact loop");
        check(fired.period == P, "Layer 1 recovers exact period P");
        check(trigger_tok == target_1p5, "Layer 1 triggers at exact 1.5x cycle");
        check(fired.escalate_gdp_anchor && fired.gdp_rho_boost > 0.0f,
              "Layer 1 emits GDP-Spectral-Anchor escalation");
        if (P >= 50) {
            check(fired.dsa_cycle_mask_lo == fired.t_loop_start + fired.period &&
                      fired.dsa_cycle_mask_hi == trigger_tok - 16,
                  "Layer 1 emits exact [t_loop_start + P, t_cur - 16) mask");
        }
    }

    // Layer 1 latency sanity across 4,096 non-repeating tokens (sliding window trim included).
    {
        SaHcbConfig cfg{};
        cfg.enable_simhash = false;
        cfg.enable_jl = false;
        SaHcbDetector det(cfg);
        const auto t0 = std::chrono::steady_clock::now();
        bool any_fp = false;
        for (int t = 0; t < 4500; ++t) {
            const auto act = det.observe(5000 + t, " w", t);
            if (act.triggered) any_fp = true;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us_per_tok =
            std::chrono::duration<double, std::micro>(t1 - t0).count() / 4500.0;
        check(!any_fp, "Layer 1 has 0 false positives on 4500 distinct tokens");
        // Keep threshold generous under ASan/UBSan (~5-10x instrumentation overhead).
        std::fprintf(stdout, "[INFO] Layer 1 CompactTokenSAM: %.3f us/tok (incl. trim)\n", us_per_tok);
#if defined(__SANITIZE_ADDRESS__)
        check(us_per_tok < 25.0, "Layer 1 latency reasonable under ASan/UBSan");
#else
        check(us_per_tok < 2.0, "Layer 1 latency < 2 us/tok");
#endif
        // Verify loop still caught after sliding window trim past 4,096 tokens.
        bool caught_after_trim = false;
        for (int t = 0; t < 64; ++t) {
            const auto act = det.observe(90000 + (t % 32), " r", 4500 + t);
            if (act.triggered && act.layer == TriggerLayer::SamExact && act.period == 32) {
                caught_after_trim = true;
                break;
            }
        }
        check(caught_after_trim, "Layer 1 catches loop after sliding 4096-token trim");
    }

    // Layer 1 suppression inside fenced code block.
    {
        SaHcbConfig cfg{};
        cfg.enable_simhash = false;
        cfg.enable_jl = false;
        SaHcbDetector det(cfg);
        (void)det.observe(10, "```\n", 0);
        bool code_fp = false;
        for (int t = 0; t < 40; ++t) {
            if (det.observe(200 + (t % 12), " a", 1 + t).triggered) code_fp = true;
        }
        (void)det.observe(11, "\n```\n", 41);
        check(!code_fp, "Layer 1 suppresses triggers inside fenced code block");
    }

    // Layer 2: Sentence SimHash-64 catches paraphrased 200-char [THINK] prose loop (msg 654eb41c-style).
    {
        SaHcbConfig cfg{};
        cfg.enable_sam = false;
        cfg.enable_jl = false;
        cfg.cooldown_tokens = 0;
        SaHcbDetector det(cfg);
        const char* loop_sents[] = {
            "Wait, let me carefully verify whether the rotary offset alignment matches the previous retrieval layer before producing the final summary response.",
            "Actually, let me carefully verify whether the rotary offset alignment matches the previous retrieval layer before producing the final summary response.",
            "Hmm, let me carefully verify whether the rotary offset alignment matches the previous retrieval layer before producing the final summary response.",
        };
        bool triggered = false;
        SaHcbAction fired{};
        int pos = 0;
        for (const char* s : loop_sents) {
            const int end_pos = pos + 35;
            const auto act = det.observe_sentence(s, pos, end_pos);
            if (act.triggered) {
                triggered = true;
                fired = act;
                break;
            }
            pos = end_pos + 1;
        }
        check(triggered && fired.layer == TriggerLayer::SimHash64 && fired.simhash_hamming <= 6,
              "Layer 2 SimHash-64 catches paraphrased 200-char prose loop (d_H <= 6)");
        check(fired.dsa_cycle_mask_lo >= 0 && fired.dsa_cycle_mask_hi > fired.dsa_cycle_mask_lo,
              "Layer 2 emits non-empty duplicate-cycle span mask");
    }

    // Layer 2: Stationary static numeric value repeated verbatim STILL triggers.
    {
        SaHcbConfig cfg{};
        cfg.enable_sam = false;
        cfg.enable_jl = false;
        cfg.cooldown_tokens = 0;
        SaHcbDetector det(cfg);
        bool triggered = false;
        int pos = 0;
        for (int r = 0; r < 3; ++r) {
            const auto act = det.observe_sentence(
                "Wait, threshold 256 keeps failing validation check inside attention buffer.",
                pos, pos + 20);
            if (act.triggered && act.layer == TriggerLayer::SimHash64) triggered = true;
            pos += 21;
        }
        check(triggered, "Layer 2 still catches loop with stationary constant numeric 256");
    }

    // Layer 2 Stationary-Numeric Guard: 0 false positives on advancing math derivations, tables, C++ loops.
    {
        SaHcbConfig cfg{};
        cfg.enable_sam = false;
        cfg.enable_jl = false;
        cfg.cooldown_tokens = 0;
        SaHcbDetector det(cfg);
        bool math_fp = false;
        int pos = 0;
        for (int step = 1; step <= 20; ++step) {
            char buf[256];
            std::snprintf(
                buf, sizeof(buf),
                "Step %d computes intermediate residual norm bound %d across active layer slice %d.",
                step, step * step, step + 10);
            if (det.observe_sentence(buf, pos, pos + 18).triggered) math_fp = true;
            pos += 19;
        }
        check(!math_fp, "Layer 2 Stationary-Numeric Guard: 0 FPs on advancing math derivation");

        det.reset();
        bool cpp_fp = false;
        pos = 0;
        for (int line = 10; line <= 30; ++line) {
            char buf[256];
            std::snprintf(
                buf, sizeof(buf),
                "Line %d processes table entry row_%d accumulator value %.2f into output buffer.",
                line, line - 10, static_cast<double>(line) * 1.25);
            if (det.observe_sentence(buf, pos, pos + 18).triggered) cpp_fp = true;
            pos += 19;
        }
        check(!cpp_fp, "Layer 2 Stationary-Numeric Guard: 0 FPs on advancing C++ loop / table rows");

        det.reset();
        bool table_fp = false;
        pos = 0;
        for (int k = 0; k < 16; ++k) {
            char buf[256];
            std::snprintf(
                buf, sizeof(buf),
                "| bucket %d | latency %.1f ms | throughput %.1f tok/s | error 0x%02x |",
                k, 6.0 + k * 0.2, 200.0 + k * 3.5, k);
            if (det.observe_sentence(buf, pos, pos + 15).triggered) table_fp = true;
            pos += 16;
        }
        check(!table_fp, "Layer 2 Stationary-Numeric Guard: 0 FPs on advancing metric table");
    }

    // Layer 3: h_39 JL-64 Cosine Recurrence (3072 -> 64).
    {
        constexpr int H = 3072;
        std::vector<float> h(H, 0.0f);
        float z0[kJlProjDim]{}, z1[kJlProjDim]{};
        for (int i = 0; i < H; ++i) {
            h[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.017f);
        }
        check(project_h39_to_jl64(h.data(), H, z0) && project_h39_to_jl64(h.data(), H, z1),
              "JL-64 projection succeeds");
        float dot = 0.0f;
        for (int j = 0; j < kJlProjDim; ++j) dot += z0[j] * z1[j];
        check(approx_eq(dot, 1.0f, 1e-4f), "JL-64 projection deterministic and unit-norm");
        h[0] = std::numeric_limits<float>::quiet_NaN();
        check(!project_h39_to_jl64(h.data(), H, z0), "JL-64 fails closed on NaN");

        SaHcbConfig cfg{};
        cfg.enable_sam = false;
        cfg.enable_simhash = false;
        cfg.cooldown_tokens = 0;
        SaHcbDetector det(cfg);
        constexpr int P = 32;
        std::vector<std::vector<float>> cycle(P, std::vector<float>(H, 0.0f));
        for (int p = 0; p < P; ++p) {
            for (int i = 0; i < H; ++i) {
                cycle[static_cast<size_t>(p)][static_cast<size_t>(i)] =
                    std::sin(static_cast<float>((p + 1) * (i + 3)) * 0.013f);
            }
        }
        bool jl_fired = false;
        SaHcbAction jl_act{};
        for (int t = 0; t < P * 2; ++t) {
            auto v = cycle[static_cast<size_t>(t % P)];
            if (t >= P) {
                // Small perturbation keeping cos >= 0.99.
                for (int i = 0; i < H; ++i) {
                    v[static_cast<size_t>(i)] += 0.01f * std::cos(static_cast<float>(i + t));
                }
            }
            const auto act = det.observe_hidden_h39(v.data(), H, t);
            if (act.triggered) {
                jl_fired = true;
                jl_act = act;
                break;
            }
        }
        check(jl_fired && jl_act.layer == TriggerLayer::JlCosine &&
                  jl_act.period == P && jl_act.jl_cosine >= kJlCosineThreshold,
              "Layer 3 JL-64 catches cosine>=0.985 recurrence at exact lag P=32");
        check(jl_act.escalate_gdp_anchor && jl_act.dsa_cycle_mask_lo == -1 &&
                  jl_act.dsa_cycle_mask_hi == -1,
              "Layer 3 early catch at P+2 tokens safely emits empty (-1, -1) mask");

        // Sustained recurrence (>= 18 duplicate tokens past cycle start) emits exact non-empty mask.
        SaHcbConfig cfg2 = cfg;
        cfg2.jl_min_consecutive = 18;
        SaHcbDetector det2(cfg2);
        bool jl2_fired = false;
        SaHcbAction jl2_act{};
        int jl2_tcur = 0;
        for (int t = 0; t < P * 2; ++t) {
            auto v = cycle[static_cast<size_t>(t % P)];
            if (t >= P) {
                for (int i = 0; i < H; ++i) {
                    v[static_cast<size_t>(i)] += 0.01f * std::cos(static_cast<float>(i + t));
                }
            }
            const auto act = det2.observe_hidden_h39(v.data(), H, t);
            if (act.triggered) {
                jl2_fired = true;
                jl2_act = act;
                jl2_tcur = t + 1;
                break;
            }
        }
        check(jl2_fired && jl2_act.dsa_cycle_mask_lo == jl2_act.t_loop_start + jl2_act.period &&
                  jl2_act.dsa_cycle_mask_hi == jl2_tcur - 16 &&
                  jl2_act.dsa_cycle_mask_hi > jl2_act.dsa_cycle_mask_lo,
              "Layer 3 sustained recurrence emits exact [t_loop_start + P, t_cur - 16) mask");
    }
}

// ---------------------------------------------------------------------------
// 4. Smooth alpha_h(T) Inverse-Mills Scaling (AJ4/AJ5) & HL >= 1000 Deadzone
// ---------------------------------------------------------------------------
void test_dsa_gumbel_scale() {
    using namespace hf::nemochonk::dsa_gumbel;

    // Registry range check for signed NEFON_DSA_GUMBEL_BETA in [-0.5, 0.5] (default "0.0").
    {
        const auto* beta_spec = hf::settings::find_spec("NEFON_DSA_GUMBEL_BETA");
        check(beta_spec != nullptr && beta_spec->has_range &&
                  beta_spec->min_value == -0.5 && beta_spec->max_value == 0.5,
              "NEFON_DSA_GUMBEL_BETA registry range widened to [-0.5, 0.5]");
    }

    // Exact 7-point Inverse-Mills knots + T <= 64K exact 0.0 + > 8M clamped at 8M.
    struct KnotExpect { double T; double lambda; };
    const KnotExpect knots[7] = {
        {   65536.0, 2.2522},
        {  131072.0, 2.5102},
        {  524288.0, 2.9691},
        { 1048576.0, 3.1770},
        { 2097152.0, 3.3737},
        { 4194304.0, 3.5606},
        { 8388608.0, 3.7392},
    };
    for (const auto& k : knots) {
        const double lam = inverse_mills_lambda(k.T);
        const double del = inverse_mills_delta(k.T);
        check(std::fabs(lam - k.lambda) < 1e-12, "exact 7-point Inverse-Mills lambda knot");
        check(std::fabs(del - (k.lambda - 2.2522)) < 1e-12, "exact 7-point Inverse-Mills delta knot");
    }
    // Midpoint piecewise log2-linear check: 256K is log2=18, exact midpoint of 128K (17) and 512K (19).
    check(std::fabs(inverse_mills_lambda(262144.0) - 0.5 * (2.5102 + 2.9691)) < 1e-12,
          "256K log2-linear interpolation exact midpoint between 128K and 512K");
    // Clamped at 8M above 8M (prevents +12.5% over-warming above 8M).
    check(std::fabs(inverse_mills_delta(16777216.0) - (3.7392 - 2.2522)) < 1e-12,
          "16M Inverse-Mills delta clamped at 8M");
    check(inverse_mills_delta(65536.0) == 0.0 && inverse_mills_delta(32768.0) == 0.0,
          "Inverse-Mills delta strictly 0.0 for T <= 65536");

    // Exact 1.0 for T <= 65,536 (both warming and cooling beta).
    check(compute_smooth_alpha(0.0, 0.20f) == 1.0f, "alpha(0, +beta) == 1.0");
    check(compute_smooth_alpha(1.0, -0.20f) == 1.0f, "alpha(1, -beta) == 1.0");
    check(compute_smooth_alpha(32768.0, 0.20f) == 1.0f, "alpha(32K, +beta) == 1.0");
    check(compute_smooth_alpha(65536.0, 0.20f) == 1.0f, "alpha(64K, +beta) == 1.0");
    check(compute_smooth_alpha(65536.0, -0.20f) == 1.0f, "alpha(64K, -beta) == 1.0");

    // Non-finite fail-closed to exact 1.0.
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();
    const float fqnan = std::numeric_limits<float>::quiet_NaN();
    const float fpinf = std::numeric_limits<float>::infinity();
    const float fninf = -std::numeric_limits<float>::infinity();
    check(compute_smooth_alpha(qnan, 0.20f) == 1.0f, "alpha(NaN T) fail-closed to 1.0");
    check(compute_smooth_alpha(pinf, 0.20f) == 1.0f, "alpha(+Inf T) fail-closed to 1.0");
    check(compute_smooth_alpha(ninf, 0.20f) == 1.0f, "alpha(-Inf T) fail-closed to 1.0");
    check(compute_smooth_alpha(-100000.0, 0.20f) == 1.0f, "alpha(negative T) fail-closed to 1.0");
    check(compute_smooth_alpha(524288.0, fqnan) == 1.0f, "alpha(NaN beta) fail-closed to 1.0");
    check(compute_smooth_alpha(524288.0, fpinf) == 1.0f, "alpha(+Inf beta) fail-closed to 1.0");
    check(compute_smooth_alpha(524288.0, fninf) == 1.0f, "alpha(-Inf beta) fail-closed to 1.0");
    check(compute_smooth_alpha(524288.0, 0.0f) == 1.0f, "alpha(0 beta) == 1.0");

    // Signed beta_h: cooling (< 1.0) and warming (> 1.0) with safe clamp [0.55, 1.45].
    const float cool_512k = compute_smooth_alpha(524288.0, -0.20f);
    const float cool_8m = compute_smooth_alpha(8388608.0, -0.20f);
    const float cool_16m = compute_smooth_alpha(16777216.0, -0.20f);
    const float cool_clamp = compute_smooth_alpha(8388608.0, -0.50f);
    check(approx_eq(cool_512k, static_cast<float>(1.0 - 0.20 * (2.9691 - 2.2522)), 1e-6f),
          "signed cooling beta=-0.20 at 512K matches exact Mills curve");
    check(approx_eq(cool_8m, static_cast<float>(1.0 - 0.20 * (3.7392 - 2.2522)), 1e-6f),
          "signed cooling beta=-0.20 at 8M matches exact Mills curve");
    check(cool_8m < cool_512k && cool_512k < 1.0f && cool_8m > kAlphaMin,
          "cooling beta decreases smoothly across 64K > 512K > 8M");
    check(cool_16m == cool_8m, "cooling above 8M clamped at 8M knot");
    check(cool_clamp == kAlphaMin && compute_smooth_alpha(8388608.0, -10.0f) == kAlphaMin,
          "cooling safely clamped at >= 0.55");

    const float warm_512k = compute_smooth_alpha(524288.0, 0.20f);
    const float warm_8m = compute_smooth_alpha(8388608.0, 0.20f);
    const float warm_16m = compute_smooth_alpha(16777216.0, 0.20f);
    const float warm_clamp = compute_smooth_alpha(8388608.0, 0.50f);
    check(approx_eq(warm_512k, static_cast<float>(1.0 + 0.20 * (2.9691 - 2.2522)), 1e-6f),
          "signed warming beta=+0.20 at 512K matches exact Mills curve");
    check(approx_eq(warm_8m, static_cast<float>(1.0 + 0.20 * (3.7392 - 2.2522)), 1e-6f),
          "signed warming beta=+0.20 at 8M matches exact Mills curve");
    check(warm_16m == warm_8m, "warming above 8M clamped at 8M knot");
    check(warm_clamp == kAlphaMax && compute_smooth_alpha(8388608.0, 10.0f) == kAlphaMax,
          "warming safely clamped at <= 1.45");

    // Strict monotonicity across all 7 knots and strict clamp <= 1.45.
    const float b_max = derive_beta_from_8m_alpha(2.0006f);
    const float a_64k = compute_smooth_alpha(65536.0, b_max);
    const float a_128k = compute_smooth_alpha(131072.0, b_max);
    const float a_512k = compute_smooth_alpha(524288.0, b_max);
    const float a_1m = compute_smooth_alpha(1048576.0, b_max);
    const float a_2m = compute_smooth_alpha(2097152.0, b_max);
    const float a_4m = compute_smooth_alpha(4194304.0, b_max);
    const float a_8m = compute_smooth_alpha(8388608.0, b_max);
    const float a_64m = compute_smooth_alpha(67108864.0, b_max);
    check(a_64k == 1.0f, "64K == 1.0");
    check(a_64k < a_128k && a_128k < a_512k && a_512k < a_1m &&
              a_1m < a_2m && a_2m < a_4m && a_4m < a_8m,
          "strict monotonic growth across all 7 Mills knots 64K..8M");
    check(approx_eq(a_8m, 1.45f, 1e-4f), "8M anchor hits 1.45");
    check(a_64m == a_8m && a_64m <= kAlphaMax, "64M clamped at 8M knot <= 1.45");

    // Real core_v6_8m 128-head mask: exact 39 sharp heads scaled, 89 broad/sink heads untouched (1.0).
    const std::vector<float> base = parse_csv_floats(hf::settings::kDsaPerHeadAlphaCoreV68mCsv);
    check(base.size() == 128, "core_v6_8m preset has 128 heads");
    std::vector<float> out(128, 0.0f);
    check(build_smooth_alpha_table(base.data(), 128, 1048576.0, 0.0f, out.data()),
          "build_smooth_alpha_table(1M) succeeds");
    int n_scaled = 0, n_unit = 0;
    bool bounds_ok = true;
    for (size_t i = 0; i < 128; ++i) {
        if (base[i] > 1.0f) {
            if (out[i] > 1.0f && out[i] <= kAlphaMax) ++n_scaled;
            else bounds_ok = false;
        } else {
            if (out[i] == 1.0f) ++n_unit;
            else bounds_ok = false;
        }
    }
    check(n_scaled == 39 && n_unit == 89 && bounds_ok,
          "exact 39/128 sharp heads scaled, 89/128 broad/sink heads stay exact 1.0");

    // Uniform NEFON_DSA_GUMBEL_BETA override applies ONLY to the 39/128 sharp heads (both + and -).
    check(build_smooth_alpha_table(base.data(), 128, 524288.0, 0.15f, out.data()),
          "build_smooth_alpha_table(512K, beta=+0.15) succeeds");
    int n_ovr_scaled = 0, n_ovr_unit = 0;
    const float expected_512k = compute_smooth_alpha(524288.0, 0.15f);
    for (size_t i = 0; i < 128; ++i) {
        if (base[i] > 1.0f) {
            if (approx_eq(out[i], expected_512k, 1e-6f)) ++n_ovr_scaled;
        } else {
            if (out[i] == 1.0f) ++n_ovr_unit;
        }
    }
    check(n_ovr_scaled == 39 && n_ovr_unit == 89,
          "uniform positive beta override applies ONLY to the 39/128 retrieval-head mask");

    check(build_smooth_alpha_table(base.data(), 128, 524288.0, -0.20f, out.data()),
          "build_smooth_alpha_table(512K, beta=-0.20 cooling) succeeds");
    int n_cool_scaled = 0, n_cool_unit = 0;
    const float expected_cool_512k = compute_smooth_alpha(524288.0, -0.20f);
    for (size_t i = 0; i < 128; ++i) {
        if (base[i] > 1.0f) {
            if (approx_eq(out[i], expected_cool_512k, 1e-6f) && out[i] < 1.0f && out[i] >= kAlphaMin)
                ++n_cool_scaled;
        } else {
            if (out[i] == 1.0f) ++n_cool_unit;
        }
    }
    check(n_cool_scaled == 39 && n_cool_unit == 89,
          "uniform negative cooling beta override applies ONLY to the 39/128 retrieval-head mask");

    // HL >= 1000 prefill beta-deadzone guard.
    check(gdp_prefill_beta_deadzone(1500.0f, 0.01f, false) == 0.01f, "deadzone off is 0-ULP no-op");
    check(gdp_prefill_beta_deadzone(1500.0f, 0.01f, true) == 0.0f, "deadzone zeroes small beta at HL>=1000");
    check(gdp_prefill_beta_deadzone(1000.0f, 0.0149f, true) == 0.0f, "deadzone boundary HL=1000");
    check(gdp_prefill_beta_deadzone(1500.0f, 0.015f, true) == 0.015f, "deadzone keeps beta >= 0.015");
    check(gdp_prefill_beta_deadzone(500.0f, 0.01f, true) == 0.01f, "deadzone keeps small beta at HL<1000");
    check(std::isnan(gdp_prefill_beta_deadzone(1500.0f, std::numeric_limits<float>::quiet_NaN(), true)),
          "deadzone preserves NaN fail-closed");
}

} // namespace

int main() {
    test_settings_registry();
    test_tkm_mtp();
    test_sa_hcb();
    test_dsa_gumbel_scale();
    std::printf("test_w96_tkm_mtp_sahcb_gumbel_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
