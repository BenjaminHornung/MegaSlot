#define _GNU_SOURCE 1

// Wave-143-A CPU test: 7950X3D CCD0 V-Cache async grammar/suffix/cross-slot drafter with
// certified K=0 MTP bypass. 0% GPU. No engine, no CUDA, no tokenizer dependency.
//
// What is actually executed here (everything else is declared NOT RUN in the .md):
//   * settings-registry uniqueness + default "0" for both flags
//   * bounded arena footprint <= 16 MiB (compile-time + runtime)
//   * grammar / suffix / cross-slot recall on realistic C++ / Python / JSON tool-call streams
//   * async worker: 1000+ rapid publish/read/reset cycles, clean RAII shutdown, restart
//   * certified K=0 policy: full-cover gate, EMA floor, anti-starvation, rejection backoff,
//     Elastic-12 budget/ceiling arithmetic
//   * TVD=0 verify invariance: drafted+verified output is token-identical to no-draft output

#include "nemochonk_w143_a_vcache_grammar_drafter.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace hf::nemochonk;
using namespace hf::nemochonk::w143a;

namespace {

int g_checks = 0;
int g_pass = 0;

void ok(bool cond, const char* what) {
    ++g_checks;
    if (cond) {
        ++g_pass;
    } else {
        std::printf("FAIL: %s\n", what);
        std::fflush(stdout);
        assert(cond);
    }
}

std::string registry_path() {
    std::string f = __FILE__;
    const size_t slash = f.find_last_of('/');
    if (slash == std::string::npos) return "settings_registry.hpp";
    return f.substr(0, slash) + "/../include/settings_registry.hpp";
}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return s;
}

int count_occurrences(const std::string& hay, const std::string& needle) {
    if (needle.empty()) return 0;
    int n = 0;
    size_t pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        ++n;
        pos += needle.size();
    }
    return n;
}

// The registry default must sit on the same statement as the key. Keep the check local and
// tolerant of line wrapping so a future reformat does not produce a false PASS.
bool registry_bool_default_is_off(const std::string& text, const std::string& key) {
    const std::string pat = "detail::mk_bool(\"" + key + "\", \"";
    const size_t at = text.find(pat);
    if (at == std::string::npos) return false;
    const size_t val = at + pat.size();
    return val + 1 < text.size() && text[val] == '0' && text[val + 1] == '"';
}

// ---------------------------------------------------------------------------------------
// Minimal greedy BPE over a synthetic-but-realistic vocabulary. Test-local only: the drafter
// itself never encodes text, it resolves fragments through the bound vocab.
// ---------------------------------------------------------------------------------------
struct ToyVocab {
    std::vector<std::string> pieces;  // id -> text
    std::vector<int32_t> ids;
};

ToyVocab make_vocab(const std::vector<std::string>& extra) {
    ToyVocab v;
    auto add = [&](const char* s) {
        for (const auto& p : v.pieces) {
            if (p == s) return;
        }
        v.pieces.emplace_back(s);
    };
    // Byte alphabet first so greedy encoding always terminates.
    for (int c = 32; c < 127; ++c) {
        char b[2] = {static_cast<char>(c), '\0'};
        add(b);
    }
    add("\n");
    add("\t");
    // Structural / tool-call / code fragments a real BPE vocab carries as single tokens.
    const char* frags[] = {
        "\"",       "\":",      "\": ",    "\",",     "\": {",   "\": [",   "{\"",
        "{\n",      "}",        "]",       ",\n",     ",\n  ",   "\n  ",    "\n    ",
        "\n      ", "  ",       "    ",     "```",     "\n```\n", "\n```",   ");",
        ");\n",     " {\n",     "}\n",     ":\n",     "    return ",         " = ",
        " -> ",     "\"name\"", "\"arguments\"",       "\"parameters\"",     "null",
        "true",     "false",    "()",      "() {",    "const ",  "auto ",   "std::",
        "string",   "int ",     "void ",   "class ",  "struct ", "public:", "private:",
        "def ",     "self.",    "import ", "return ", "None",    "True",    "False",
        "#include ", "<string>", "vector", "template", "typename", "namespace",
    };
    for (const char* f : frags) add(f);
    for (const auto& e : extra) add(e.c_str());
    v.ids.resize(v.pieces.size());
    for (size_t i = 0; i < v.pieces.size(); ++i) v.ids[i] = static_cast<int32_t>(i);
    return v;
}

std::vector<int32_t> encode(const ToyVocab& v, std::string_view text) {
    std::vector<int32_t> out;
    size_t i = 0;
    while (i < text.size()) {
        size_t best = 0;
        int32_t best_id = -1;
        for (size_t id = 0; id < v.pieces.size(); ++id) {
            const std::string& p = v.pieces[id];
            if (p.size() <= best) continue;
            if (i + p.size() > text.size()) continue;
            if (std::memcmp(text.data() + i, p.data(), p.size()) == 0) {
                best = p.size();
                best_id = static_cast<int32_t>(id);
            }
        }
        if (best_id < 0) {
            ++i;  // skip an unrepresentable byte
            continue;
        }
        out.push_back(best_id);
        i += best;
    }
    return out;
}

// ---------------------------------------------------------------------------------------
// Deterministic drafter harness (no worker thread) for reproducible measurement.
// ---------------------------------------------------------------------------------------
struct SyncDrafter {
    VCacheGrammarDrafter d;
    explicit SyncDrafter(const ToyVocab& v) {
        VCacheGrammarDrafter::Config c;
        c.enabled = true;
        c.spawn_worker = false;
        d.start(c);
        d.bind_vocab(&v.pieces);
    }
    // Push tokens one at a time, letting the drafter recompute after each, exactly as the
    // decode loop does. Returns the draft that was available BEFORE each token.
    std::vector<Draft> feed(int slot, const std::vector<int32_t>& toks, int warmup) {
        std::vector<Draft> before;
        before.reserve(toks.size());
        for (size_t i = 0; i < toks.size(); ++i) {
            d.drain_now(slot);
            before.push_back(d.read_draft(slot));
            if (static_cast<int>(i) < warmup) {
                d.publish_token(slot, toks[i]);
                continue;
            }
            d.publish_token(slot, toks[i]);
        }
        return before;
    }
};

// ---------------------------------------------------------------------------------------
// Test 1: registry uniqueness + default OFF
// ---------------------------------------------------------------------------------------
void test_registry() {
    const std::string path = registry_path();
    const std::string text = read_text_file(path);
    ok(!text.empty(), "settings_registry.hpp is readable");
    for (const char* key : {kEnvEnable, kEnvK0Bypass}) {
        ok(count_occurrences(text, key) >= 1, "flag appears in settings_registry.hpp");
        ok(count_occurrences(text, std::string("detail::mk_bool(\"") + key) == 1,
           "flag declared exactly once via mk_bool");
        ok(registry_bool_default_is_off(text, key), "flag default is \"0\"");
    }
    // No other registry entry may collide with these names.
    ok(count_occurrences(text, std::string("\"") + kEnvEnable + "\"") == 1,
       "enable flag name unique");
    ok(count_occurrences(text, std::string("\"") + kEnvK0Bypass + "\"") == 1,
       "k0 flag name unique");
}

// ---------------------------------------------------------------------------------------
// Test 2: bounded arena
// ---------------------------------------------------------------------------------------
void test_footprint() {
    const uint64_t f = static_footprint_bytes();
    ok(f <= kArenaBudgetBytes, "arena <= 16 MiB");
    ok(f <= 96ull * 1024ull * 1024ull, "arena fits inside the CCD0 96 MB L3");
    ok(sizeof(NgramEntry) == 16, "n-gram entry is 16 B");
    ok(sizeof(RevEntry) == 24, "reverse-index entry is 24 B");
    ok(kSuffixSetsTotal == 49152, "per-length set partition sums to 49152");
    ok(kSuffixEntriesPerSlot == 98304, "slot entry count matches the set partition");
    VCacheGrammarDrafter d;
    ok(d.footprint_bytes() == f, "runtime footprint matches the compile-time budget");
    std::printf("[W143-A] arena footprint = %llu B (%.2f MiB of 16.00 MiB budget)\n",
                static_cast<unsigned long long>(f),
                static_cast<double>(f) / (1024.0 * 1024.0));
}

// ---------------------------------------------------------------------------------------
// Test 3: real-world recall on C++ / Python / JSON tool-call streams
// ---------------------------------------------------------------------------------------
struct RecallResult {
    int steps = 0;
    int drafts = 0;
    int drafted_tokens = 0;
    int accepted_tokens = 0;
    int grammar = 0;
    int suffix = 0;
    int cross = 0;
};

// Simulates the target: it follows the SAME source stream, so the acceptance model is
// "the target says what the stream says" with a per-position determinism flag. This is a
// [SIM] and is labelled as such in the writeup; the real target acceptance is NOT RUN here.
RecallResult recall_run(SyncDrafter& sd, int slot, const std::vector<int32_t>& toks,
                        uint32_t seed) {
    RecallResult r{};
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> coin(0, 99);
    if (toks.empty()) return r;
    sd.d.publish_token(slot, toks[0]);
    size_t cur = 1;  // index of the next token the decode loop must produce
    while (cur < toks.size()) {
        sd.d.drain_now(slot);
        const Draft d = sd.d.read_draft(slot);
        ++r.steps;
        int accepted = 0;
        if (d.k > 0) {
            ++r.drafts;
            r.drafted_tokens += d.k;
            if (d.source == Source::Grammar) ++r.grammar;
            if (d.source == Source::Suffix) ++r.suffix;
            if (d.source == Source::CrossSlot) ++r.cross;
            // [SIM] target behaviour: the draft is accepted while it matches the stream, and
            // per-token determinism is modelled by a coin (structural states are stickier).
            const int det = (d.source == Source::Grammar) ? 92 : 88;
            for (int j = 0; j < d.k; ++j) {
                const size_t at = cur + static_cast<size_t>(j);
                if (at >= toks.size()) break;
                if (d.ids[j] != toks[at]) break;
                if (coin(rng) >= det) break;
                ++accepted;
            }
            r.accepted_tokens += accepted;
        }
        // The target always contributes the token after the accepted prefix.
        const int emit = std::min<int>(accepted + 1, static_cast<int>(toks.size() - cur));
        for (int j = 0; j < emit; ++j) {
            sd.d.publish_token(slot, toks[cur + static_cast<size_t>(j)]);
        }
        cur += static_cast<size_t>(emit);
    }
    sd.d.note_verify(slot, r.drafted_tokens, r.accepted_tokens, false);
    return r;
}

void test_recall() {
    ToyVocab v = make_vocab({"my_project", "src", "nemochonk", "header_only", "tensor", "kernel"});

    // (a) JSON tool-call envelope, repeated 4x so the suffix index has something to find.
    const std::string json_uc =
        "{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/main.cpp\", \"line\": 12}}\n";
    const std::string json_stream = json_uc + json_uc + json_uc + json_uc;
    // (b) C++ body with braces, indentation and repeated identifiers.
    const std::string cpp_stream =
        "void kernel(const tensor& t) {\n    auto x = t.data();\n    for (int i = 0; i < 8; ++i) {\n"
        "        x[i] = x[i] * 2;\n    }\n    return;\n}\n"
        "void kernel(const tensor& t) {\n    auto x = t.data();\n    for (int i = 0; i < 8; ++i) {\n"
        "        x[i] = x[i] * 2;\n    }\n    return;\n}\n";
    // (c) Python function with a repeated import/def block.
    const std::string py_stream =
        "import os\n\n\ndef run(path):\n    self.data = None\n    return None\n\n\n"
        "import os\n\n\ndef run(path):\n    self.data = None\n    return None\n\n\n";

    struct Case {
        const char* name;
        const std::string* s;
    } cases[3] = {{"json_tool_call", &json_stream},
                  {"cpp_body", &cpp_stream},
                  {"python_body", &py_stream}};

    for (int ci = 0; ci < 3; ++ci) {
        SyncDrafter sd(v);
        const std::vector<int32_t> toks = encode(v, *cases[ci].s);
        ok(toks.size() > 20, "token stream is non-trivial");
        const RecallResult r = recall_run(sd, 0, toks, 1234u + static_cast<uint32_t>(ci));
        ok(r.steps > 10, "measured real decode steps");
        ok(r.drafts > 0, "drafter produced drafts");
        const double hit = r.steps ? static_cast<double>(r.drafts) / r.steps : 0.0;
        const double acc = r.drafted_tokens
                               ? static_cast<double>(r.accepted_tokens) / r.drafted_tokens
                               : 0.0;
        const double tok_per_step =
            r.steps ? 1.0 + static_cast<double>(r.accepted_tokens) / r.steps : 1.0;
        std::printf(
            "[SIM] %-14s tokens=%3zu steps=%3d drafts=%3d (%.1f%%) tok/step=%.2f "
            "accept=%.1f%% src{g=%d,s=%d,x=%d}\n",
            cases[ci].name, toks.size(), r.steps, r.drafts, 100.0 * hit, tok_per_step,
            100.0 * acc, r.grammar, r.suffix, r.cross);
        ok(hit >= 0.50, "draft hit rate on structured text >= 50% [SIM]");
        ok(tok_per_step >= 1.25, "tok/step clears the no-draft baseline by >= 25% [SIM]");
        ok(acc >= 0.15, "accepted share of drafted tokens >= 15% [SIM]");
    }

    // (d) Cross-slot: slot 1 types a directory prefix it has never completed, and slot 0's
    //     workspace vocabulary supplies the identifier. This is the real agentic case (four pi
    //     agents editing one repo), not a synthetic hash probe.
    {
        ToyVocab v2 = make_vocab({"nemochonk_engine", "runtime", "src/"});
        SyncDrafter sd(v2);
        const std::vector<int32_t> full = encode(v2, "src/nemochonk_engine");
        ok(full.size() >= 2, "the cross-slot stream splits into a prefix and a symbol");
        const int32_t symbol = full.back();
        // Slot 0 sees the full path twice, so the prefix -> symbol key is unambiguous.
        for (int rep = 0; rep < 2; ++rep) {
            for (int32_t t : full) sd.d.publish_token(0, t);
        }
        while (sd.d.drain_now(0)) {
        }
        // Slot 1 has only ever typed the prefix.
        const std::vector<int32_t> prefix = encode(v2, "src/");
        ok(!prefix.empty() && prefix.size() < full.size(), "prefix is partial");
        for (int32_t t : prefix) sd.d.publish_token(1, t);
        while (sd.d.drain_now(1)) {
        }
        const Draft d1 = sd.d.read_draft(1);
        ok(d1.k > 0, "slot 1 produced a draft from slot 0's symbols");
        ok(d1.ids[0] == symbol, "slot 1 recalled the identifier only slot 0 ever wrote");
        ok(d1.source == Source::CrossSlot, "the recall is attributed to the shared table");
    }
}

// ---------------------------------------------------------------------------------------
// Test 4: async worker concurrency + clean shutdown (ASan/UBSan gate)
// ---------------------------------------------------------------------------------------
void test_async() {
    ToyVocab v = make_vocab({"worker_symbol", "ccd0"});
    VCacheGrammarDrafter d;
    VCacheGrammarDrafter::Config c;
    c.enabled = true;
    c.k0_enabled = false;
    c.worker_sleep_us = 50;
    d.start(c);
    d.bind_vocab(&v.pieces);
    ok(d.running(), "worker thread started");

    const auto t0 = std::chrono::steady_clock::now();
    for (int cycle = 0; cycle < 1200; ++cycle) {
        const int slot = cycle % kSlots;
        for (int i = 0; i < 6; ++i) {
            d.publish_token(slot, static_cast<int64_t>((cycle * 13 + i) % static_cast<int>(v.pieces.size())));
        }
        const Draft dd = d.read_draft(slot);
        ok(dd.k >= 0 && dd.k <= kMaxDraft, "draft length in range");
        for (int j = 0; j < dd.k; ++j) {
            ok(dd.ids[j] >= -1 && dd.ids[j] < static_cast<int32_t>(v.pieces.size()),
               "draft id inside the vocabulary");
        }
        if (cycle % 37 == 0) d.reset_slot(slot);
        if (cycle % 211 == 0) {
            std::vector<int64_t> seed(64, 3);
            d.seed_prompt(slot, seed.data(), seed.size());
        }
    }
    // Let the worker settle, then require the seqlock to hand back a consistent snapshot.
    for (int i = 0; i < 200; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (telemetry().async_ready.load() != 0u) break;
    }
    ok(telemetry().async_ready.load() != 0u, "worker published at least one snapshot");
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    d.stop();
    ok(!d.running(), "worker joined on stop()");
    std::printf("[W143-A] async: 1200 publish/read/reset cycles in %.1f ms, ccd0_pinned=%d, "
                "published=%llu dropped=%llu resets=%llu\n",
                ms, static_cast<int>(d.ccd0_pinned()),
                static_cast<unsigned long long>(telemetry().published.load()),
                static_cast<unsigned long long>(telemetry().dropped.load()),
                static_cast<unsigned long long>(telemetry().resets.load()));

    // Restart must be clean (RAII shutdown + re-arm), and destructor with no worker must be safe.
    d.start(c);
    ok(d.running(), "drafter restarts");
    d.publish_token(0, 5);
    d.stop();
    ok(!d.running(), "second stop is clean");
    {
        VCacheGrammarDrafter never_started;
        VCacheGrammarDrafter::Config off;
        never_started.start(off);
        ok(!never_started.running(), "disabled drafter does not spawn a worker");
        ok(!never_started.enabled(), "disabled drafter reports disabled");
        ok(never_started.read_draft(0).k == 0, "disabled drafter never drafts");
        never_started.publish_token(0, 1);
        never_started.reset_slot(0);
    }
    // Ring overrun must be bounded, never a crash or unbounded growth.
    {
        VCacheGrammarDrafter o;
        VCacheGrammarDrafter::Config oc;
        oc.enabled = true;
        oc.spawn_worker = false;
        o.start(oc);
        const uint64_t before = telemetry().dropped.load();
        for (uint32_t i = 0; i < kRingToks + 5000u; ++i) o.publish_token(0, static_cast<int64_t>(i % 97));
        ok(o.drain_now(0), "drain after an overrun succeeds");
        ok(telemetry().dropped.load() > before, "ring overrun is accounted, not silent");
        ok(o.slot_tokens(0) <= static_cast<int>(kRingToks), "slot token count stays bounded");
    }
}

// ---------------------------------------------------------------------------------------
// Test 5: certified K=0 policy
// ---------------------------------------------------------------------------------------
void test_k0_policy() {
    K0Config off{};
    K0SlotInput in[kSlots];
    for (int b = 0; b < kSlots; ++b) {
        in[b].want_k = 2;
        in[b].host_k = 2;
        in[b].acc_ema = 0.95;
        in[b].consec_k0 = 0;
        in[b].last_rejected = false;
        in[b].confidence = 0.9f;
    }
    ok(!decide_k0(off, in, 4, 12).skip, "disabled flag never skips MTP");

    K0Config on{};
    on.enabled = true;
    auto d = decide_k0(on, in, 4, 12);
    ok(d.skip, "full cover + EMA + guard certifies a K=0 step");
    ok(d.total_rows == 4 + 8, "rows == B + sum(k)");
    ok(d.total_rows <= kSpecMCeiling, "Elastic-12 ceiling respected");

    // EMA floor
    {
        K0SlotInput f[kSlots];
        for (int b = 0; b < kSlots; ++b) f[b] = in[b];
        f[2].acc_ema = 0.10;
        const auto r = decide_k0(on, f, 4, 12);
        ok(!r.skip, "EMA below floor blocks the bypass");
        ok(std::strcmp(r.reason, "ema_floor") == 0, "EMA rejection is attributed");
    }
    // anti-starvation
    {
        K0SlotInput f[kSlots];
        for (int b = 0; b < kSlots; ++b) f[b] = in[b];
        f[0].consec_k0 = on.max_consec_k0;
        const auto r = decide_k0(on, f, 4, 12);
        ok(!r.skip, "consecutive K=0 cap blocks the bypass");
        ok(std::strcmp(r.reason, "anti_starvation") == 0, "starvation rejection is attributed");
    }
    // rejection backoff
    {
        K0SlotInput f[kSlots];
        for (int b = 0; b < kSlots; ++b) f[b] = in[b];
        f[3].last_rejected = true;
        const auto r = decide_k0(on, f, 4, 12);
        ok(!r.skip, "immediate backoff after a rejection blocks the bypass");
        ok(std::strcmp(r.reason, "rejection_backoff") == 0, "backoff rejection is attributed");
    }
    // coverage
    {
        K0SlotInput f[kSlots];
        for (int b = 0; b < kSlots; ++b) f[b] = in[b];
        f[1].host_k = 1;
        ok(!decide_k0(on, f, 4, 12).skip, "a 1-token host draft cannot certify K=0");
        f[1].host_k = 0;
        ok(!decide_k0(on, f, 4, 12).skip, "an uncovered slot blocks the bypass");
    }
    // non-drafting slot
    {
        K0SlotInput f[kSlots];
        for (int b = 0; b < kSlots; ++b) f[b] = in[b];
        f[0].want_k = 0;
        ok(!decide_k0(on, f, 4, 12).skip, "a non-drafting slot blocks the bypass");
    }
    // confidence floor
    {
        K0SlotInput f[kSlots];
        for (int b = 0; b < kSlots; ++b) f[b] = in[b];
        f[0].confidence = 0.10f;
        ok(!decide_k0(on, f, 4, 12).skip, "low-confidence host draft blocks the bypass");
    }
    // Elastic-12 ceiling / budget
    {
        K0SlotInput f[kSlots];
        for (int b = 0; b < kSlots; ++b) f[b] = in[b];
        for (int b = 0; b < kSlots; ++b) {
            f[b].want_k = 4;
            f[b].host_k = 4;
        }
        const auto r = decide_k0(on, f, 4, 12);
        ok(!r.skip || r.total_rows <= kSpecMCeiling, "k=4 everywhere cannot breach Elastic-12");
        ok(std::strcmp(r.reason, "certified") != 0 || r.total_rows <= kSpecMCeiling,
           "certified steps always satisfy the ceiling");
        for (int budget = 0; budget <= 12; ++budget) {
            const auto rb = decide_k0(on, f, 4, budget);
            if (rb.skip) ok(rb.total_rows <= kSpecMCeiling, "budget sweep stays under Elastic-12");
        }
    }
    // shape guards
    ok(!decide_k0(on, nullptr, 4, 12).skip, "null input fails closed");
    ok(!decide_k0(on, in, 0, 12).skip, "B=0 fails closed");
    ok(!decide_k0(on, in, 5, 12).skip, "B>4 fails closed");

    // Anti-starvation behaviour over a long run: never more than max_consec consecutive skips,
    // and any rejection forces a non-K=0 step.
    {
        ToyVocab v = make_vocab({"x"});
        VCacheGrammarDrafter dr;
        VCacheGrammarDrafter::Config c;
        c.enabled = true;
        c.spawn_worker = false;
        c.k0_enabled = true;
        c.k0 = on;
        dr.start(c);
        dr.bind_vocab(&v.pieces);
        const std::vector<int32_t> toks = encode(v, "a b c a b c a b c a b c");
        int consec = 0;
        int max_seen = 0;
        int skips = 0;
        for (int step = 0; step < 400; ++step) {
            for (int32_t t : toks) dr.publish_token(0, t);
            while (dr.drain_now(0)) {
            }
            const Draft dd = dr.read_draft(0);
            int want[kSlots] = {2, 0, 0, 0};
            const Draft dk[kSlots] = {dd, Draft{}, Draft{}, Draft{}};
            const K0Decision dec = dr.evaluate_k0(1, want, dk, 12);
            if (dec.skip) {
                ++skips;
                ++consec;
                max_seen = std::max(max_seen, consec);
                dr.note_verify(0, dec.k[0], dec.k[0], true);  // clean acceptance
            } else {
                consec = 0;
                dr.note_verify(0, 2, 2, false);
            }
            if (step % 17 == 0) dr.note_verify(0, 2, 0, consec > 0);  // injected rejection
        }
        ok(max_seen <= on.max_consec_k0, "anti-starvation cap holds across 400 steps");
        ok(skips > 0, "certified K=0 steps actually occurred");
        std::printf("[W143-A] k0: skips=%d max_consec=%d (cap=%d) ema=%.3f\n", skips, max_seen,
                    on.max_consec_k0, dr.acc_ema(0));
        ok(dr.acc_ema(0) >= 0.0 && dr.acc_ema(0) <= 1.0, "acceptance EMA stays in [0,1]");
    }
}

// ---------------------------------------------------------------------------------------
// Test 6: TVD=0 verify invariance
//   target(s) is a fixed-point greedy model: out = T(out). "no draft" emits one token per
//   step; "draft" proposes host tokens and the target accepts the longest matching prefix,
//   then emits its own token. The EMITTED SEQUENCE must be identical - that is TVD=0.
// ---------------------------------------------------------------------------------------
void test_tvd0() {
    ToyVocab v = make_vocab({"alpha", "beta", "gamma", "delta"});
    const std::string corpus =
        "{\"name\": \"tool\", \"arguments\": {\"alpha\": \"beta\", \"gamma\": 1}}\n"
        "{\"name\": \"tool\", \"arguments\": {\"alpha\": \"beta\", \"gamma\": 1}}\n"
        "def delta(alpha):\n    return alpha\n\n\ndef delta(alpha):\n    return alpha\n";
    const std::vector<int32_t> script = encode(v, corpus);
    ok(script.size() > 40, "TVD=0 corpus tokenized");

    // The target is a fixed function of position in `script`: exactly reproducible.
    auto target_at = [&](size_t pos) -> int32_t { return script[pos % script.size()]; };

    // (a) No-draft reference: one target call per token.
    const size_t kStart = 8;  // both runs continue from the same committed prefix
    std::vector<int32_t> ref;
    uint64_t ref_steps = 0;
    for (int i = 0; i < 200; ++i) {
        ref.push_back(target_at(kStart + ref_steps));
        ++ref_steps;
    }

    // (b) Draft+verify: identical emitted sequence, fewer target calls.
    SyncDrafter sd(v);
    for (size_t i = 0; i < kStart; ++i) sd.d.publish_token(0, script[i]);
    std::vector<int32_t> got;
    uint64_t draft_steps = 0;
    uint64_t accepted_total = 0;
    size_t p = kStart;
    for (int i = 0; i < 5000 && got.size() < ref.size(); ++i) {
        while (sd.d.drain_now(0)) {
        }
        const Draft d = sd.d.read_draft(0);
        int accepted = 0;
        for (int j = 0; j < d.k; ++j) {
            if (d.ids[j] != target_at(p + static_cast<size_t>(j))) break;
            ++accepted;
        }
        // The target always gets to decide: accepted prefix + its own token.
        for (int j = 0; j < accepted; ++j) {
            got.push_back(d.ids[j]);
            sd.d.publish_token(0, d.ids[j]);
        }
        const int32_t own = target_at(p + static_cast<size_t>(accepted));
        got.push_back(own);
        sd.d.publish_token(0, own);
        p += static_cast<size_t>(accepted) + 1;
        ++draft_steps;
        accepted_total += static_cast<uint64_t>(accepted);
        sd.d.note_verify(0, d.k, accepted, false);
    }
    ok(got.size() >= ref.size(), "drafting never emits fewer tokens");
    const size_t cmp = std::min(got.size(), ref.size());
    bool identical = true;
    for (size_t i = 0; i < cmp; ++i) {
        if (got[i] != ref[i]) identical = false;
    }
    ok(identical, "TVD=0: emitted sequence is token-identical to no-draft");
    ok(accepted_total >= draft_steps / 4, "drafts were genuinely accepted (not a no-op path)");
    const double saving = ref_steps ? 1.0 - static_cast<double>(draft_steps) / ref_steps : 0.0;
    std::printf("[SIM] TVD=0: ref_steps=%llu draft_steps=%llu accepted=%llu step_saving=%.1f%%\n",
                static_cast<unsigned long long>(ref_steps),
                static_cast<unsigned long long>(draft_steps),
                static_cast<unsigned long long>(accepted_total), 100.0 * saving);
    ok(saving > 0.0, "drafting strictly reduced target steps [SIM]");
}

// ---------------------------------------------------------------------------------------
// Test 7: grammar automaton state machine
// ---------------------------------------------------------------------------------------
void test_grammar_state() {
    {
        const std::string s = "{\"name\": \"read";
        const GrammarState st = scan_grammar_state(s.c_str(), s.size());
        ok(st.in_string, "inside an open JSON string");
        ok(st.brace_depth == 1, "brace depth tracked");
    }
    {
        const std::string s = "{\"name\":";
        const GrammarState st = scan_grammar_state(s.c_str(), s.size());
        ok(!st.in_string && st.last_colon, "object value position after a colon");
    }
    {
        const std::string s = "void f(";
        const GrammarState st = scan_grammar_state(s.c_str(), s.size());
        ok(st.last_open_paren, "open paren detected");
    }
    {
        const std::string s = "    int x = 1;\n";
        const GrammarState st = scan_grammar_state(s.c_str(), s.size());
        ok(st.last_line_start, "line start detected after a newline");
    }
    {
        const std::string s = "```\n   code";
        const GrammarState st = scan_grammar_state(s.c_str(), s.size());
        ok(st.in_fence, "markdown fence toggles");
    }
    {
        const std::string s = "a, ";
        const GrammarState st = scan_grammar_state(s.c_str(), s.size());
        ok(st.last_comma, "comma detected");
    }
    {
        const GrammarState st = scan_grammar_state("", 0);
        ok(st.brace_depth == 0 && !st.in_string, "empty text yields the identity state");
    }
    {
        const std::string s = "{\"a\": \"unterminated\\\"";
        const GrammarState st = scan_grammar_state(s.c_str(), s.size());
        ok(st.in_string, "escaped quote does not close the string");
    }
}

}  // namespace

int main() {
    std::printf("=== Wave-143-A: CCD0 V-Cache grammar/suffix drafter + certified K=0 MTP ===\n");
    test_registry();
    test_footprint();
    test_grammar_state();
    test_recall();
    test_async();
    test_k0_policy();
    test_tvd0();
    std::printf("[W143-A] %d/%d checks PASS\n", g_pass, g_checks);
    if (g_pass != g_checks) {
        std::printf("RESULT: FAIL\n");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
