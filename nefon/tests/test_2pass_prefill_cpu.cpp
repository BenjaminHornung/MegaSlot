// W9-2 CPU Unit Tests for PF-9 D1 2-Pass Coarse-to-Fine Prefill
// Pure C++20 stdlib-only, 0% GPU. Designed to run standalone under ASan + UBSan:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Inefon/include nefon/tests/test_2pass_prefill_cpu.cpp -o /tmp/test_2pass_prefill_cpu

#include "nemochonk_2pass_prefill.hpp"
#include "settings_registry.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using hf::nemochonk::prefill_2pass::Config;
using hf::nemochonk::prefill_2pass::Result;
using hf::nemochonk::prefill_2pass::TwoPassPrefillIndex;
using hf::nemochonk::prefill_2pass::clamp_budget_tokens;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct Corpus1M {
    std::string full_text;
    std::string head_marker = "HEAD_SINK_SENTINEL_0001";
    std::string tail_marker = "TAIL_SINK_SENTINEL_9999";
};

// Builds a ~1,024-chunk (~4.1 MB, ~1M-token equiv with 4 chars/tok) mixed repo/log corpus
// matching PF-9's adversarial test suite, plus dedicated 4K head and 8K tail sinks.
Corpus1M build_1m_corpus() {
    Corpus1M c;
    constexpr size_t kChunkChars = 4096;
    constexpr size_t kMiddleChunks = 1024;
    constexpr size_t kHeadChunks = 4;  // 4K tokens = 16 KB
    constexpr size_t kTailChunks = 8;  // 8K tokens = 32 KB

    c.full_text.reserve((kHeadChunks + kMiddleChunks + kTailChunks) * kChunkChars + 4096);

    auto pad_chunk = [](std::string body, size_t target_len) -> std::string {
        const std::string filler =
            " The system continued normal operation without reporting any status changes "
            "during monitoring interval. standard getter wrapper for field value item name.\n";
        while (body.size() < target_len) {
            const size_t remain = target_len - body.size();
            if (remain >= filler.size()) {
                body.append(filler);
            } else {
                // Pad remainder with spaces + newline (never slice a word into a fake rare token)
                if (remain > 1) body.append(remain - 1, ' ');
                body.push_back('\n');
            }
        }
        if (body.size() > target_len) {
            body.resize(target_len);
            body.back() = '\n';
        }
        return body;
    };

    // Head sink (16 KB)
    for (size_t i = 0; i < kHeadChunks; ++i) {
        std::string hdr = (i == 0)
            ? (c.head_marker + " system configuration bootstrap header\n")
            : ("head sink context block " + std::to_string(i) + "\n");
        c.full_text.append(pad_chunk(std::move(hdr), kChunkChars));
    }

    // Middle 1,024 chunks (4 MB)
    for (size_t i = 0; i < kMiddleChunks; ++i) {
        std::string body;
        if (i % 3 == 0) {
            body = "{\"ts\":\"2026-12-24T10:00:00Z\",\"lvl\":\"INFO\",\"svc\":\"worker\","
                   "\"msg\":\"heartbeat status ok\",\"ms\":12,\"retry\":3} "
                   "module worker logger info config timeout 30 ctx run ok\n";
        } else if (i % 3 == 1) {
            body = "The system continued normal operation without reporting any status changes "
                   "during monitoring interval " + std::to_string(i) + ". "
                   "standard getter wrapper for field value item name.\n";
        } else {
            body = "def process_batch(self, item, ctx): name = item.name; "
                   "if name is None: return None; result = ctx.lookup(name); "
                   "if result == 0: return 0; return result + 1\n";
        }

        // Inject PF-9 adversarial ground-truth targets
        if (i == 317) {
            body += "COBALT-ANCHOR-73915 temperature 67.8 C uuid 550e8400-e29b-41d4-a716-446655440000\n";
        } else if (i == 412) {
            body += "def verify_auth_token(auth_token, expected_token): if auth_token != expected_token: return True\n";
        } else if (i == 608) {
            body += "def drain_ring_buffer(buf, n): i = 0; while i <= n: emit(buf[i]); i = i + 1\n";
        } else if (i == 155) {
            body += "ingress_gateway maps to quota_enforcer_quartz\n";
        } else if (i == 641) {
            body += "quota_enforcer_quartz delegates to ledger_commit_4419\n";
        } else if (i == 102) {
            body += "route_alpha maps to handler_zephyr\n";
        } else if (i == 589) {
            body += "handler_zephyr delegates to vault_obsidian\n";
        } else if (i == 871) {
            body += "vault_obsidian contains ledger_omega_99182\n";
        } else if (i == 905) {
            body += "arena_trim_lru_watermark shrinks cached expert slab under oom hysteresis\n";
        } else if (i == 210) {
            body += "chain_step_zero maps to chain_step_one\n";
        } else if (i == 340) {
            body += "chain_step_one maps to chain_step_two\n";
        } else if (i == 470) {
            body += "chain_step_two maps to chain_step_three\n";
        } else if (i == 720) {
            body += "chain_step_three maps to chain_step_four_final\n";
        }

        // Global count target: 120 occurrences (> 64 chunk budget)
        if ((i * 37) % 1024 < 120) {
            body += "legacy_call_xyz\n";
        }
        // Flat-margin paraphrase distractor across 16 chunks
        if (i >= 20 && i < 36) {
            body += "generic_flat_token alpha_flat beta_flat\n";
        }

        c.full_text.append(pad_chunk(std::move(body), kChunkChars));
    }

    // Tail sink (32 KB)
    for (size_t i = 0; i < kTailChunks; ++i) {
        std::string tail = (i + 1 == kTailChunks)
            ? (c.tail_marker + " final user question tail marker\n")
            : ("tail sink context block " + std::to_string(i) + "\n");
        c.full_text.append(pad_chunk(std::move(tail), kChunkChars));
    }
    return c;
}

void run_tests() {
    std::printf("Building 1,024-chunk (~4.1 MB, ~1M-tok equiv) corpus...\n");
    const Corpus1M corpus = build_1m_corpus();

    Config cfg;
    cfg.chunk_size_tokens = 1024;
    cfg.stride_tokens = 1024;
    cfg.head_sink_tokens = 4096;
    cfg.tail_sink_tokens = 8192;
    cfg.budget_tokens = 65536;
    cfg.max_chunks = 64;
    cfg.per_round_k = 22;
    cfg.max_rounds = 3;
    cfg.chars_per_token = 4.0;
    cfg.use_df_filter = true;
    cfg.enable_multihop = true;

    TwoPassPrefillIndex idx(corpus.full_text, cfg);
    std::printf("  Index built: chunks=%zu df_cap=%zu build_ms=%.2f ms (input=%zu bytes)\n",
                idx.num_chunks(), idx.df_bridge_cap(), idx.build_ms(), corpus.full_text.size());
    CHECK(idx.num_chunks() == 1024);
    CHECK(idx.df_bridge_cap() == 20); // max(2, floor(0.02 * 1024)) = 20

    // 1. 1-hop buried 36-char UUID + anchor + head/tail preservation
    {
        const std::string q = "What is next to 550e8400-e29b-41d4-a716-446655440000 and COBALT-ANCHOR-73915?";
        Result r = idx.select(q);
        std::string out = idx.assemble(corpus.full_text, r);
        std::printf("  [1-hop UUID+anchor] bypassed=%d chunks=%zu hops=%d query_ms=%.3f ms out=%zu bytes flags=%s\n",
                    r.bypassed ? 1 : 0, r.selected_chunks, r.hop_rounds, r.query_ms, out.size(),
                    r.flags.to_string().c_str());
        CHECK(!r.bypassed);
        CHECK(r.query_ms < 2.0);
        CHECK(out.size() < corpus.full_text.size() / 20);
        CHECK(out.find("550e8400-e29b-41d4-a716-446655440000") != std::string::npos);
        CHECK(out.find("COBALT-ANCHOR-73915") != std::string::npos);
        CHECK(out.find("67.8 C") != std::string::npos);
        CHECK(out.find(corpus.head_marker) != std::string::npos);
        CHECK(out.find(corpus.tail_marker) != std::string::npos);
    }

    // 2. Located 1-char bugs (==/!= and </<=)
    {
        Result r_eq = idx.select("Inspect verify_auth_token for == vs != bug");
        std::string out_eq = idx.assemble(corpus.full_text, r_eq);
        CHECK(!r_eq.bypassed);
        CHECK(out_eq.find("auth_token != expected_token") != std::string::npos);
        CHECK(r_eq.query_ms < 2.0);

        Result r_lt = idx.select("Inspect drain_ring_buffer for < vs <= off-by-one");
        std::string out_lt = idx.assemble(corpus.full_text, r_lt);
        CHECK(!r_lt.bypassed);
        CHECK(out_lt.find("while i <= n") != std::string::npos);
        CHECK(r_lt.query_ms < 2.0);
        std::printf("  [located bugs]      eq_ms=%.3f ms lt_ms=%.3f ms (both 100%% recall)\n",
                    r_eq.query_ms, r_lt.query_ms);
    }

    // 3. 2-hop cross-file call chain
    {
        Result r = idx.select("What ledger does ingress_gateway write to?");
        std::string out = idx.assemble(corpus.full_text, r);
        std::printf("  [2-hop chain]       bypassed=%d chunks=%zu hops=%d query_ms=%.3f ms flags=%s\n",
                    r.bypassed ? 1 : 0, r.selected_chunks, r.hop_rounds, r.query_ms,
                    r.flags.to_string().c_str());
        CHECK(!r.bypassed);
        CHECK(out.find("ingress_gateway") != std::string::npos);
        CHECK(out.find("quota_enforcer_quartz") != std::string::npos);
        CHECK(out.find("ledger_commit_4419") != std::string::npos);
        CHECK(r.query_ms < 2.0);
    }

    // 4. 3-hop zero-overlap chain: single-shot vs naive (no DF) vs DF-filtered D1-3hop
    {
        const std::string q3 = "What output does route_alpha resolve to?";

        // 4a. Single-shot baseline (multihop off) -> misses hops 2 & 3 (1/3 recall!)
        Config cfg_1shot = cfg;
        cfg_1shot.enable_multihop = false;
        TwoPassPrefillIndex idx_1shot(corpus.full_text, cfg_1shot);
        Result r1 = idx_1shot.select(q3);
        std::string out1 = idx_1shot.assemble(corpus.full_text, r1);
        const int hits1 = (out1.find("route_alpha") != std::string::npos ? 1 : 0) +
                          (out1.find("vault_obsidian") != std::string::npos ? 1 : 0) +
                          (out1.find("ledger_omega_99182") != std::string::npos ? 1 : 0);
        CHECK(hits1 == 1);

        // 4b. Naive 3-round without DF filter -> polluted by stopwords!
        Config cfg_naive = cfg;
        cfg_naive.use_df_filter = false;
        TwoPassPrefillIndex idx_naive(corpus.full_text, cfg_naive);
        Result rn = idx_naive.select(q3);
        CHECK(rn.flags.bridge_truncated || rn.selected_chunks > 20);

        // 4c. DF-filtered D1-3hop -> exact 3/3 (100%) recall in < 2 ms!
        Result r3 = idx.select(q3);
        std::string out3 = idx.assemble(corpus.full_text, r3);
        const int hits3 = (out3.find("route_alpha") != std::string::npos ? 1 : 0) +
                          (out3.find("vault_obsidian") != std::string::npos ? 1 : 0) +
                          (out3.find("ledger_omega_99182") != std::string::npos ? 1 : 0);
        std::printf("  [3-hop DF-filtered] bypassed=%d hops=%d chunks=%zu raw=%d/3 query_ms=%.3f ms flags=%s (1shot=%d/3, naive_trunc=%d)\n",
                    r3.bypassed ? 1 : 0, r3.hop_rounds, r3.selected_chunks, hits3, r3.query_ms,
                    r3.flags.to_string().c_str(), hits1, rn.flags.bridge_truncated ? 1 : 0);
        CHECK(!r3.bypassed);
        CHECK(r3.hop_rounds == 3);
        CHECK(hits3 == 3);
        CHECK(r3.query_ms < 2.0);
        // Causal order: chunk 102 < 589 < 871
        const size_t p1 = out3.find("route_alpha");
        const size_t p2 = out3.find("vault_obsidian");
        const size_t p3 = out3.find("ledger_omega_99182");
        CHECK(p1 < p2 && p2 < p3);
    }

    // 5. 4-hop chain exceeds max_rounds=3 -> bridge_truncated fail-closed!
    {
        Result r4 = idx.select("Where does chain_step_zero terminate?");
        std::printf("  [4-hop truncated]   bypassed=%d flags=%s\n",
                    r4.bypassed ? 1 : 0, r4.flags.to_string().c_str());
        CHECK(r4.bypassed);
        CHECK(r4.flags.bridge_truncated);
    }

    // 6. Fail-closed safety gate (100% effective recall on adversarial queries!)
    {
        const Result r_gc = idx.select("How many legacy_call_xyz occurrences exist across all files?");
        CHECK(r_gc.bypassed && r_gc.flags.global_agg);

        const Result r_ca = idx.select("count all warnings in the log");
        CHECK(r_ca.bypassed && r_ca.flags.global_agg);

        const Result r_ht = idx.select("how many total errors happened");
        CHECK(r_ht.bypassed && r_ht.flags.global_agg);

        const Result r_le = idx.select("list every endpoint in the service");
        CHECK(r_le.bypassed && r_le.flags.global_agg);

        const Result r_se = idx.select("summarize the entire architecture document");
        CHECK(r_se.bypassed && r_se.flags.global_agg);

        // German unlocalized quantifiers
        const Result r_de_alle = idx.select("Zeige alle Fehler im Protokoll");
        CHECK(r_de_alle.bypassed && r_de_alle.flags.global_agg);
        const Result r_de_gesamt = idx.select("Gib mir den gesamt Ueberblick");
        CHECK(r_de_gesamt.bypassed && r_de_gesamt.flags.global_agg);
        const Result r_de_jedes = idx.select("Pruefe jedes Modul auf Fehler");
        CHECK(r_de_jedes.bypassed && r_de_jedes.flags.global_agg);

        // Unlocated bug hunts
        const Result r_bh1 = idx.select("Find any auth bug in the entire repo");
        CHECK(r_bh1.bypassed && r_bh1.flags.bug_hunt);
        const Result r_bh2 = idx.select("Check every loop for off-by-one errors");
        CHECK(r_bh2.bypassed && r_bh2.flags.bug_hunt);
        const Result r_bh3 = idx.select("Find any bug in the parser");
        CHECK(r_bh3.bypassed && r_bh3.flags.bug_hunt);

        // Absence proof
        const Result r_abs = idx.select("Verify that no file calls deprecated_sha1 anywhere in the repo");
        CHECK(r_abs.bypassed && r_abs.flags.absence);

        // Zero-hit semantic paraphrase
        const Result r_sem = idx.select("Where does memory pressure trigger eviction under load?");
        CHECK(r_sem.bypassed && r_sem.flags.low_margin);

        // Flat-margin paraphrase (16 identical low-score chunks)
        const Result r_flat = idx.select("generic_flat_token alpha_flat beta_flat");
        CHECK(r_flat.bypassed && r_flat.flags.low_margin);

        // Stale tombstone index
        Config cfg_stale = cfg;
        cfg_stale.stale_tombstone_ratio = 0.25;
        TwoPassPrefillIndex idx_stale(corpus.full_text, cfg_stale);
        const Result r_stale = idx_stale.select("What is COBALT-ANCHOR-73915?");
        CHECK(r_stale.bypassed && r_stale.flags.index_stale);

        // Over-budget (tight cap)
        Config cfg_tight = cfg;
        cfg_tight.max_chunks = 2;
        cfg_tight.enable_multihop = false;
        TwoPassPrefillIndex idx_tight(corpus.full_text, cfg_tight);
        const Result r_over = idx_tight.select("generic_flat_token");
        CHECK(r_over.bypassed && r_over.flags.over_budget);

        std::printf("  [fail-closed suite] 16/16 adversarial triggers bypassed=true (100%% effective recall)\n");
    }

    // 7. Under-budget bypass (zero modification, zero copy)
    {
        const std::string tiny = "Short context mentioning COBALT-ANCHOR-73915 once.";
        Result r = TwoPassPrefillIndex::compress(tiny, "COBALT-ANCHOR-73915", cfg);
        CHECK(r.bypassed);
        CHECK(r.flags.under_budget);
        CHECK(r.output.empty());
        CHECK(r.input_chars == tiny.size());
        CHECK(r.output_chars == tiny.size());
        std::printf("  [under-budget]      bypassed=%d flags=%s\n",
                    r.bypassed ? 1 : 0, r.flags.to_string().c_str());
    }

    // 8. Causal ordering + overlapping stride=512 merge (no duplicate bytes!)
    {
        Config cfg_ov = cfg;
        cfg_ov.stride_tokens = 512; // 50% overlap!
        TwoPassPrefillIndex idx_ov(corpus.full_text, cfg_ov);
        Result r = idx_ov.select("Compare route_alpha with COBALT-ANCHOR-73915 and drain_ring_buffer");
        std::string out = idx_ov.assemble(corpus.full_text, r);
        CHECK(!r.bypassed);
        for (size_t i = 1; i < r.selected_chunk_ids.size(); ++i) {
            CHECK(r.selected_chunk_ids[i - 1] < r.selected_chunk_ids[i]);
        }
        // Check exact head + tail preserved byte-for-byte
        CHECK(out.compare(0, r.head_end_byte, corpus.full_text, 0, r.head_end_byte) == 0);
        const size_t tail_len = corpus.full_text.size() - r.tail_start_byte;
        CHECK(out.size() >= tail_len);
        CHECK(out.compare(out.size() - tail_len, tail_len,
                          corpus.full_text, r.tail_start_byte, tail_len) == 0);
        // Check exact single occurrence of needle (no overlap duplication!)
        const size_t first_hit = out.find("COBALT-ANCHOR-73915");
        CHECK(first_hit != std::string::npos);
        CHECK(out.find("COBALT-ANCHOR-73915", first_hit + 1) == std::string::npos);
        // Check strict causal ordering of scattered hits
        const size_t p_alpha = out.find("route_alpha");
        const size_t p_anchor = out.find("COBALT-ANCHOR-73915");
        const size_t p_drain = out.find("drain_ring_buffer");
        CHECK(p_alpha < p_anchor && p_anchor < p_drain);
        std::printf("  [overlap+causal]    bypassed=%d chunks=%zu stride=512 out=%zu bytes flags=%s (no dupes, exact head/tail)\n",
                    r.bypassed ? 1 : 0, r.selected_chunks, out.size(), r.flags.to_string().c_str());
    }

    // 9. Settings registry registration & clamping
    {
        const auto* sp_en = hf::settings::find_spec("NEFON_2PASS_PREFILL");
        CHECK(sp_en != nullptr);
        if (sp_en) {
            CHECK(sp_en->type == hf::settings::Type::Bool);
            CHECK(std::string(sp_en->default_value) == "0");
            CHECK(!sp_en->reserved);
        }
        const auto* sp_bg = hf::settings::find_spec("NEFON_2PASS_BUDGET_TOKENS");
        CHECK(sp_bg != nullptr);
        if (sp_bg) {
            CHECK(sp_bg->type == hf::settings::Type::Int);
            CHECK(std::string(sp_bg->default_value) == "65536");
            CHECK(sp_bg->has_range);
            CHECK(sp_bg->min_value == 8192.0);
            CHECK(sp_bg->max_value == 262144.0);
            CHECK(!sp_bg->reserved);
        }
        CHECK(clamp_budget_tokens(100) == 8192);
        CHECK(clamp_budget_tokens(65536) == 65536);
        CHECK(clamp_budget_tokens(999999) == 262144);
        std::printf("  [settings_registry] NEFON_2PASS_PREFILL=0, NEFON_2PASS_BUDGET_TOKENS=65536 [8192,262144] OK\n");
    }

    // 10. R13-2 Alt A — All 5 Reproduced Silent-Drop Bug Regression Tests
    {
        // Bug 1: Paraphrase + 1 rare distractor must fail closed (low_margin = true).
        {
            std::string text;
            for (int i = 0; i < 64; ++i) {
                text += "normal monitoring log entry heartbeat status ok worker module " +
                        std::to_string(i) + "\n";
                if (i == 17) {
                    text += "rare_unmatched_distractor_word appeared in an unrelated diagnostic note\n";
                }
                text.append(1024, ' ');
                text.push_back('\n');
            }
            Config c1;
            c1.chunk_size_tokens = 256;
            c1.stride_tokens = 256;
            c1.head_sink_tokens = 256;
            c1.tail_sink_tokens = 256;
            c1.max_chunks = 32;
            c1.force_enable = true;
            TwoPassPrefillIndex i1(text, c1);
            // Only 1 natural content word ("unrelated") matches a distractor while 4 others miss.
            const Result r_para = i1.select("Where does thermal throttling reduce clock frequency unrelated?");
            CHECK(r_para.bypassed && r_para.flags.low_margin);
            std::printf("  [R13-2 Bug 1]       paraphrase+1 rare distractor bypassed=%d flags=%s\n",
                        r_para.bypassed ? 1 : 0, r_para.flags.to_string().c_str());
        }

        // Bug 2: Round-2 frontier with > per_round_k (26 > 22) valid bridge candidates
        //        must retain ALL candidates above threshold instead of hard-truncating at 22.
        {
            std::string text;
            // Head sink
            text.append(256, 'H');
            text.push_back('\n');
            // Hop-1 chunk (chunk 0)
            text += "seed_entry_xyz links_to bridge_hub_alpha\n";
            text.append(1024, ' ');
            text.push_back('\n');
            // 26 Hop-2 bridge chunks (chunks 1..26); ONLY the last one links to Hop-3 answer!
            for (int b = 0; b < 26; ++b) {
                text += "bridge_hub_alpha worker_node_" + std::to_string(b);
                if (b == 25) {
                    text += " forwards_to final_hop3_target_99999";
                }
                text.push_back('\n');
                text.append(1024, ' ');
                text.push_back('\n');
            }
            // Hop-3 chunk (chunk 27)
            text += "final_hop3_target_99999 payload=SUCCESS_ANSWER_42\n";
            text.append(1024, ' ');
            text.push_back('\n');
            // Distractor filler chunks so compression reduces size and df_cap >= 28
            for (int d = 0; d < 120; ++d) {
                text += "filler normal status ok entry " + std::to_string(d) + "\n";
                text.append(1024, ' ');
                text.push_back('\n');
            }
            // Tail sink
            text.append(256, 'T');
            text.push_back('\n');

            Config c2;
            c2.chunk_size_tokens = 256;
            c2.stride_tokens = 256;
            c2.head_sink_tokens = 64;
            c2.tail_sink_tokens = 64;
            c2.per_round_k = 22;
            c2.max_rounds = 3;
            c2.df_bridge_cap_override = 30;
            c2.max_chunks = 64;
            c2.force_enable = true;
            TwoPassPrefillIndex i2(text, c2);
            const Result r_b2 = i2.select("Where does seed_entry_xyz route?");
            const std::string out_b2 = i2.assemble(text, r_b2);
            CHECK(!r_b2.bypassed);
            CHECK(r_b2.selected_chunks >= 28); // 1 seed + all 26 hop-2 + 1 hop-3
            CHECK(out_b2.find("SUCCESS_ANSWER_42") != std::string::npos);
            std::printf("  [R13-2 Bug 2]       retained all %zu (> per_round_k=22) bridge chunks, hop3 hit OK\n",
                        r_b2.selected_chunks);
        }

        // Bug 3: top1 - cutoff tie must fail closed (even when margin_tau = 0.0!).
        {
            std::string text;
            text.append(256, 'H');
            text.push_back('\n');
            for (int i = 0; i < 40; ++i) {
                text += (i < 25) ? "exact_tie_symbol_zz\n" : "background filler entry\n";
                text.append(1024, ' ');
                text.push_back('\n');
            }
            text.append(256, 'T');
            text.push_back('\n');

            Config c3;
            c3.chunk_size_tokens = 256;
            c3.stride_tokens = 256;
            c3.head_sink_tokens = 64;
            c3.tail_sink_tokens = 64;
            c3.per_round_k = 22;
            c3.margin_tau = 0.0; // old `<` bug allowed top1 == cutoff!
            c3.max_chunks = 64;
            c3.enable_multihop = false;
            c3.force_enable = true;
            TwoPassPrefillIndex i3(text, c3);
            const Result r_tie = i3.select("exact_tie_symbol_zz");
            CHECK(r_tie.bypassed && r_tie.flags.low_margin);
            std::printf("  [R13-2 Bug 3]       top1==cutoff tie (margin=%.4f, tau=0.0) bypassed=%d flags=%s\n",
                        r_tie.margin, r_tie.bypassed ? 1 : 0, r_tie.flags.to_string().c_str());
        }

        // Bug 4: Decimal/signed/scientific numeric tokenizer preservation.
        {
            std::vector<std::string_view> toks;
            hf::nemochonk::prefill_2pass::detail::tokenize_lower(
                "signal -42.5 dbm pi=3.14 tol 1e-5 gain +2.5e+3 ver 1.2.3", toks);
            auto has_tok = [&](std::string_view t) {
                for (auto x : toks) {
                    if (x == t) return true;
                }
                return false;
            };
            CHECK(has_tok("-42.5"));
            CHECK(has_tok("dbm"));
            CHECK(has_tok("3.14"));
            CHECK(has_tok("1e-5"));
            CHECK(has_tok("+2.5e+3"));
            CHECK(!has_tok("42"));
            CHECK(!has_tok("5"));

            // End-to-end signed decimal retrieval in corpus
            std::string text;
            text.append(256, 'H');
            text.push_back('\n');
            for (int i = 0; i < 60; ++i) {
                if (i == 33) {
                    text += "rf_sensor reading -42.5 dBm calibrated tolerance 1e-5\n";
                } else {
                    text += "rf_sensor reading +42.5 dBm nominal value 42 5\n";
                }
                text.append(1024, ' ');
                text.push_back('\n');
            }
            text.append(256, 'T');
            text.push_back('\n');

            Config c4;
            c4.chunk_size_tokens = 256;
            c4.stride_tokens = 256;
            c4.head_sink_tokens = 64;
            c4.tail_sink_tokens = 64;
            c4.max_chunks = 32;
            c4.enable_multihop = false;
            c4.force_enable = true;
            TwoPassPrefillIndex i4(text, c4);
            const Result r_num = i4.select("What reading has -42.5 dBm and 1e-5?");
            const std::string out_num = i4.assemble(text, r_num);
            CHECK(!r_num.bypassed);
            CHECK(out_num.find("-42.5 dBm calibrated tolerance 1e-5") != std::string::npos);
            CHECK(r_num.selected_chunks >= 1 && r_num.selected_chunks <= 22);
            // Exact negative-decimal + scientific query selects the single exact chunk (0 false hits).
            const Result r_exact_num = i4.select("-42.5 1e-5");
            const std::string out_exact_num = i4.assemble(text, r_exact_num);
            CHECK(!r_exact_num.bypassed);
            CHECK(r_exact_num.selected_chunks == 1);
            CHECK(out_exact_num.find("-42.5 dBm calibrated tolerance 1e-5") != std::string::npos);
            std::printf("  [R13-2 Bug 4]       tokenizer keeps -42.5/3.14/1e-5/+2.5e+3 intact (sel=%zu, exact_sel=%zu)\n",
                        r_num.selected_chunks, r_exact_num.selected_chunks);
        }

        // Bug 5: Default 65K effective_max_chunks must accommodate 3 * 22 = 66 chunks (not 52).
        {
            Config c5; // pure defaults: budget=65536, max_chunks=0, per_round_k=22, max_rounds=3
            TwoPassPrefillIndex i5("default config check", c5);
            const size_t emc = i5.effective_max_chunks();
            CHECK(c5.budget_tokens == 65536);
            CHECK(c5.max_chunks == 0);
            CHECK(emc >= static_cast<size_t>(c5.max_rounds) * c5.per_round_k);
            CHECK(emc == 66);
            std::printf("  [R13-2 Bug 5]       default 65K effective_max_chunks=%zu (>= 3*22=66)\n", emc);
        }
    }
}

} // namespace

int main() {
    run_tests();
    std::printf("\nSUMMARY: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
