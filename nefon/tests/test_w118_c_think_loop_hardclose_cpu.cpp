// Wave-118 Track C CPU unit test (0% GPU, ASan+UBSan): [THINK] loop hard-close escalation.
// It reproduces the four live :4481 incidents [M] as CPU simulations [SIM]:
//   A  req_id=68: inline_ordinal fires, spectral_anchor is armed, then the ordinal count goes
//      on with varying per-line text ("4641 bash grep append ...\n4642 multi_tool parallel
//      read 3\n..."). The pre-W118 control flow never force-closes within 43,016 tokens. The
//      W118 flow force-closes [/THINK] <= 768 tokens after the anchor. A [THINK] re-entry in
//      the same turn cannot arm a second anchor, and persistent verify cues are suppressed.
//   B1 req_id=46: a ~450-token verbatim paragraph loop is caught in < 1,500 tokens, in [THINK]
//      and in content. Negative controls are real repo C++/Python/Markdown files and
//      synthetic boilerplate; all must give 0 false positives.
//   B2 " ?_ ?_ ..." (the old guard never fires: lexical gate) and "will will ..." streaks
//      force-close at once and never arm spectral_anchor.
//   B3 NEFON_THINK_SAFETY_MAX_TOKENS: 16384 / 32768 persistent / 0 off / explicit
//      think_budget > 0 takes precedence.
//   Registry: the new keys are registered with their defaults, and no setting name is
//      duplicated.
#include "nemochonk_http_server.hpp"
#include "nemochonk_w118_think_hardclose.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace hf;
using namespace hf::nemochonk;
namespace w118 = hf::nemochonk::w118;

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// Deterministic toy BPE-ish tokenizer (same scheme as test_w109): letter runs (optionally with
// one leading space), single digits, single punctuation, whitespace runs.
struct ToyTok {
    std::unordered_map<std::string, int64_t> ids;
    int64_t id(const std::string& p) {
        auto it = ids.find(p);
        if (it != ids.end()) return it->second;
        const int64_t v = static_cast<int64_t>(ids.size()) + 1000;
        ids.emplace(p, v);
        return v;
    }
    std::vector<std::string> split(const std::string& s) const {
        std::vector<std::string> out;
        size_t i = 0;
        while (i < s.size()) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            size_t j = i + 1;
            if (c == ' ' && i + 1 < s.size() && std::isalpha(static_cast<unsigned char>(s[i + 1]))) {
                while (j < s.size() && (std::isalpha(static_cast<unsigned char>(s[j])) || s[j] == '_')) ++j;
            } else if (std::isalpha(c) || c == '_') {
                while (j < s.size() && (std::isalpha(static_cast<unsigned char>(s[j])) || s[j] == '_')) ++j;
            } else if (c == ' ' || c == '\t') {
                while (j < s.size() && (s[j] == ' ' || s[j] == '\t')) ++j;
            }
            out.emplace_back(s.substr(i, j - i));
            i = j;
        }
        return out;
    }
};

struct Tk {
    int64_t id;
    std::string piece;
};
using Stream = std::vector<Tk>;
constexpr int64_t kReenterThink = -7;  // sim marker: [/THINK] + [THINK] re-entry in the same turn

void append(Stream& st, ToyTok& tt, const std::string& text) {
    for (auto& p : tt.split(text)) st.push_back({tt.id(p), p});
}

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(s >> 33);
    }
    uint32_t below(uint32_t n) { return next() % n; }
};

const std::vector<std::string>& vocab() {
    static const std::vector<std::string> v = {
        "bash", "grep", "append", "multi_tool", "parallel", "read", "write", "edit", "file", "line",
        "check", "count", "verify", "src", "include", "header", "kernel", "server", "token", "patch",
        "apply", "diff", "build", "test", "suite", "cache", "slot", "prefill", "decode", "batch",
        "guard", "loop", "think", "close", "anchor", "spectral", "ordinal", "detector", "stream",
        "config", "budget", "request", "queue", "sidecar", "engine", "layer", "expert", "router",
        "tensor", "shape", "offset", "index", "range", "window", "period", "block", "hash", "ring",
        "value", "state", "reset", "flag", "path", "module", "function", "return", "compile",
    };
    return v;
}

std::string random_words(Lcg& rng, int min_w, int max_w) {
    const auto& v = vocab();
    const int k = min_w + static_cast<int>(rng.below(static_cast<uint32_t>(max_w - min_w + 1)));
    std::string s;
    for (int i = 0; i < k; ++i) {
        s += ' ';
        s += v[rng.below(static_cast<uint32_t>(v.size()))];
        if (rng.below(9) == 0) s += " " + std::to_string(rng.below(7) + 1);
    }
    return s;
}

// Non-looping random prose (no line-leading numbers).
void append_random_prose(Stream& st, ToyTok& tt, Lcg& rng, size_t target_tokens) {
    while (st.size() < target_tokens) {
        std::string line = "The" + random_words(rng, 6, 16);
        line += (rng.below(3) == 0) ? ".\n" : ", ";
        append(st, tt, line);
    }
    st.resize(target_tokens);
}

// ---------------------------------------------------------------------------------------
// Simulated server [THINK] branch (mirrors run_generation_impl emit_one, pre/post W118)
// ---------------------------------------------------------------------------------------
enum class Policy { Legacy, W118 };

struct SimOut {
    int anchors = 0;
    int64_t first_anchor_at = -1;
    int64_t close_at = -1;   // 1-based token index of the force-close decision, -1 = never
    std::string reason;
    bool persistent_disabled = false;
};

void configure_think_guard(PersistentContentLoopGuard& g) {
    g.reset();
    g.allow_tool_call_latch = false;
    g.inline_ordinal_enabled = true;
    g.fast_short_loop_enabled = true;
    g.ws_norm_enabled = false;
}

// Verbatim copy of the server's Wave-110 pure 1-token streak probe.
bool pure_1tok_streak_probe(const std::string& think_tail) {
    if (think_tail.size() < 24) return false;
    const size_t n = think_tail.size();
    for (size_t p = 2; p <= 16 && p * 8 <= n; ++p) {
        bool all_eq = true;
        for (size_t k = 1; k < 8; ++k) {
            if (think_tail.compare(n - p, p, think_tail, n - (k + 1) * p, p) != 0) {
                all_eq = false;
                break;
            }
        }
        if (all_eq) return true;
    }
    return false;
}

SimOut sim_think(const Stream& st, Policy pol, int64_t safety_cap = 0, bool anchor_available = true,
                 bool hardclose_enabled = true, PersistentVerifyController* pc = nullptr) {
    SimOut out;
    PersistentContentLoopGuard g;
    configure_think_guard(g);
    std::string think_tail;
    bool anchor_tried = false;
    bool recovered = false;
    bool force_close = false;
    w118::ThinkHardClose hc;
    hc.configure(hardclose_enabled, safety_cap);
    int64_t idx = 0;
    for (const Tk& t : st) {
        ++idx;
        if (t.id == kReenterThink) {
            // server: think-open reset block (anchor_tried reset per segment, W118 latch kept)
            configure_think_guard(g);
            think_tail.clear();
            anchor_tried = false;
            recovered = false;
            hc.begin_think_segment();
            continue;
        }
        if (!recovered) {
            think_tail += t.piece;
            if (think_tail.size() > 2048) think_tail.erase(0, think_tail.size() - 2048);
            g.observe(t.id, t.piece);
            if (g.due_for_check()) {
                g.mark_checked();
                if (g.check(think_tail)) {
                    const char* suf = content_loop_trigger_suffix(g.last_trigger);
                    std::string reason = std::string("think_loop:") + (suf && suf[0] ? suf : "exact");
                    const bool pure = pure_1tok_streak_probe(think_tail);
                    bool arm = false;
                    if (pol == Policy::Legacy) {
                        arm = !pure && anchor_available && !anchor_tried;
                    } else {
                        arm = hc.on_guard_trigger(pure, anchor_available, anchor_tried) ==
                              w118::ThinkHardClose::Verdict::ArmAnchor;
                    }
                    if (arm) {
                        anchor_tried = true;
                        if (pol == Policy::W118) hc.note_anchor_armed();
                        ++out.anchors;
                        if (out.first_anchor_at < 0) out.first_anchor_at = idx;
                        configure_think_guard(g);
                        think_tail.clear();
                    } else {
                        if (pol == Policy::W118 && hc.last_verdict_post_anchor) reason += ":post_anchor";
                        out.reason = reason;
                        force_close = true;
                        recovered = true;
                    }
                }
            }
        }
        if (pol == Policy::W118 && !force_close && !recovered) {
            const auto trig = hc.observe_think(t.id, t.piece);
            if (trig != w118::HardCloseTrigger::None) {
                out.reason = w118::hard_close_reason(trig);
                force_close = true;
                recovered = true;
            }
        }
        if (force_close) {
            out.close_at = idx;
            if (pc && pol == Policy::W118) {
                pc->disable_for_turn("think_loop_recovered");  // server: Bug A(c)
                out.persistent_disabled = true;
            }
            return out;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------
// Bug A
// ---------------------------------------------------------------------------------------
Stream make_req68_stream(ToyTok& tt, size_t total_tokens) {
    Stream st;
    append(st, tt, "The user wants the multi tool plan. Let me enumerate the steps.\n");
    int n = 4601;
    // Phase 1: ~10 identical-template ordinal lines -> inline_ordinal fires once.
    for (; n <= 4610; ++n) append(st, tt, std::to_string(n) + " multi_tool parallel read\n");
    // Phase 2: the count goes on, per-line text varies (the live req_id=68 shape).
    Lcg rng(68);
    while (st.size() < total_tokens) {
        append(st, tt, std::to_string(n++) + random_words(rng, 2, 6) + "\n");
    }
    st.resize(total_tokens);
    return st;
}

void test_bug_a_req68() {
    ToyTok tt;
    const Stream st = make_req68_stream(tt, 43016);

    const SimOut legacy = sim_think(st, Policy::Legacy);
    std::printf("  info: A legacy anchors=%d first_anchor_at=%lld close_at=%lld reason=%s\n",
                legacy.anchors, static_cast<long long>(legacy.first_anchor_at),
                static_cast<long long>(legacy.close_at), legacy.reason.c_str());
    check(legacy.anchors == 1, "A legacy: inline_ordinal fired once and armed spectral_anchor");
    check(legacy.close_at < 0, "A legacy: NEVER force-closes [/THINK] within 43,016 tokens (bug reproduced)");

    const SimOut neo = sim_think(st, Policy::W118);
    std::printf("  info: A w118 anchors=%d first_anchor_at=%lld close_at=%lld (+%lld after anchor) reason=%s\n",
                neo.anchors, static_cast<long long>(neo.first_anchor_at),
                static_cast<long long>(neo.close_at),
                static_cast<long long>(neo.close_at - neo.first_anchor_at), neo.reason.c_str());
    check(neo.anchors == 1, "A w118: exactly one spectral_anchor");
    check(neo.first_anchor_at == legacy.first_anchor_at, "A w118: anchor fires at the same token as legacy");
    check(neo.close_at > neo.first_anchor_at, "A w118: force-close happens after the anchor");
    check(neo.close_at - neo.first_anchor_at <= 768, "A w118: force-close <= 768 tokens after spectral_anchor");
    check(neo.reason == "think_loop:post_anchor_ordinal" ||
              neo.reason == "think_loop:inline_ordinal:post_anchor",
          "A w118: post-anchor reason");

    // Switch off -> exact legacy semantics.
    const SimOut off = sim_think(st, Policy::W118, 0, true, /*hardclose_enabled=*/false);
    check(off.anchors == 1 && off.close_at < 0, "A NEFON_THINK_LOOP_HARDCLOSE=0: identical to legacy");

    // No engine anchor available -> immediate force-close on the first trigger (both policies).
    const SimOut na_l = sim_think(st, Policy::Legacy, 0, false);
    const SimOut na_n = sim_think(st, Policy::W118, 0, false);
    check(na_l.anchors == 0 && na_n.anchors == 0 && na_l.close_at == na_n.close_at && na_n.close_at > 0,
          "A anchor unavailable: identical immediate close");

    // [THINK] re-entry in the same turn: template loop -> anchor -> prose -> [/THINK][THINK]
    // -> template loop again. Legacy re-arms a 2nd anchor (per-segment reset, no close);
    // W118 keeps the per-turn latch and force-closes on the re-trigger.
    ToyTok tt2;
    Lcg r3(3);
    Stream st3;
    append(st3, tt2, "Plan.\n");
    for (int n = 10; n < 20; ++n) append(st3, tt2, std::to_string(n) + " multi_tool parallel read\n");
    append_random_prose(st3, tt2, r3, st3.size() + 150);
    st3.push_back({kReenterThink, ""});
    for (int n = 200; n < 212; ++n) append(st3, tt2, std::to_string(n) + " multi_tool parallel read\n");
    append_random_prose(st3, tt2, r3, st3.size() + 3000);
    const SimOut l3 = sim_think(st3, Policy::Legacy);
    const SimOut n3 = sim_think(st3, Policy::W118);
    std::printf("  info: A re-entry legacy anchors=%d close=%lld | w118 anchors=%d close=%lld reason=%s\n",
                l3.anchors, static_cast<long long>(l3.close_at), n3.anchors,
                static_cast<long long>(n3.close_at), n3.reason.c_str());
    check(l3.anchors == 2 && l3.close_at < 0, "A re-entry legacy: 2 anchors, never closes");
    check(n3.anchors == 1 && n3.close_at > 0, "A re-entry w118: 1 anchor then force-close");
    check(n3.reason.find("post_anchor") != std::string::npos, "A re-entry w118: post_anchor reason");

    // Bug A(c): persistent request -> verify cues suppressed for the rest of the turn.
    PersistentVerifyController pc;
    pc.continuous = true;
    pc.max_checks = 6;
    pc.max_continuous_nudges = 6;
    pc.min_headroom = 64;
    pc.think_close_id = 35;
    pc.cue_ids = {9001, 9002, 9003};
    pc.cue_text = "\nWait verify.\n";
    pc.observe_think_phase(true, "[THINK]");
    const SimOut pers = sim_think(st, Policy::W118, 32768, true, true, &pc);
    check(pers.close_at > 0 && pers.persistent_disabled, "A(c) persistent: force-close disables persistent ctrl");
    check(!pc.should_intercept(true, 35, 4096), "A(c) persistent: no verify-cue re-injection after force-close");
    check(pc.stop_reason == "think_loop_recovered", "A(c) persistent: stop_reason=think_loop_recovered");
}

// Ordinal runaway without anchor, and legitimate numbered lists.
void test_ordinal_tracker() {
    ToyTok tt;
    Lcg rng(7);
    // 300 consecutive line-leading ordinals with varied text -> runaway at 256.
    Stream st;
    for (int n = 1; n <= 300; ++n) append(st, tt, std::to_string(n) + "." + random_words(rng, 3, 8) + "\n");
    w118::ThinkHardClose hc;
    hc.configure(true, 0);
    w118::HardCloseTrigger trig = w118::HardCloseTrigger::None;
    for (const Tk& t : st) {
        trig = hc.observe_think(t.id, t.piece);
        if (trig != w118::HardCloseTrigger::None) break;
    }
    check(trig == w118::HardCloseTrigger::OrdinalRunaway, "ordinal: 256-line +1 runaway closes without anchor");

    // Legit: 5 numbered plans of 40 steps each, separated by prose -> no trigger.
    Stream legit;
    for (int plan = 0; plan < 5; ++plan) {
        append(legit, tt, "Now the next plan:\n");
        for (int n = 1; n <= 40; ++n) {
            append(legit, tt, std::to_string(n) + ". " + random_words(rng, 4, 10) + "\n");
            if (rng.below(4) == 0) append(legit, tt, "   detail:" + random_words(rng, 3, 6) + "\n");
        }
        append_random_prose(legit, tt, rng, legit.size() + 400);
    }
    w118::ThinkHardClose hc2;
    hc2.configure(true, 0);
    bool any = false;
    for (const Tk& t : legit) any |= hc2.observe_think(t.id, t.piece) != w118::HardCloseTrigger::None;
    check(!any, "ordinal: 5x40-step numbered plans -> 0 false positives");

    // Post-anchor rule needs the SAME run: a new list started after an anchor is not closed.
    w118::ThinkHardClose hc3;
    hc3.configure(true, 0);
    Stream pre;
    for (int n = 1; n <= 10; ++n) append(pre, tt, std::to_string(n) + random_words(rng, 3, 5) + "\n");
    for (const Tk& t : pre) (void)hc3.observe_think(t.id, t.piece);
    hc3.note_anchor_armed();
    Stream post;
    append_random_prose(post, tt, rng, 600);  // breaks the run (> 4 non-numbered lines)
    for (int n = 1; n <= 12; ++n) append(post, tt, std::to_string(n) + random_words(rng, 3, 5) + "\n");
    bool any3 = false;
    for (const Tk& t : post) any3 |= hc3.observe_think(t.id, t.piece) != w118::HardCloseTrigger::None;
    check(!any3, "ordinal: fresh numbered list after anchor is not treated as continuation");

    // Numbers inside ``` fences are ignored.
    w118::LineOrdinalTracker lt;
    lt.observe("```\n");
    for (int n = 1; n <= 300; ++n) lt.observe(std::to_string(n) + " x\n");
    lt.observe("```\n");
    check(lt.run_len() == 0, "ordinal: fenced numbered lines ignored");
    // Tokenization independence: digits split across pieces and "\n" attached to the number.
    w118::LineOrdinalTracker lt2;
    lt2.observe("46");
    lt2.observe("41 bash grep\n46");
    lt2.observe("4");
    lt2.observe("2 multi_tool read 3\n4643");
    lt2.observe(" edit\n");
    check(lt2.run_len() == 3 && lt2.last_value() == 4643, "ordinal: split-digit pieces parsed (4641..4643)");
}

// ---------------------------------------------------------------------------------------
// Bug B1
// ---------------------------------------------------------------------------------------
std::string make_paragraph(Lcg& rng, ToyTok& tt, int target_tokens) {
    std::string para;
    while (static_cast<int>(tt.split(para).size()) < target_tokens) {
        para += "We" + random_words(rng, 5, 12) + (rng.below(2) ? ". " : ", ");
    }
    para += "\n";
    return para;
}

void test_bug_b1_req46() {
    ToyTok tt;
    Lcg rng(46);
    Stream st;
    append_random_prose(st, tt, rng, 3000);  // healthy prefix
    const std::string para = make_paragraph(rng, tt, 450);
    const int P = static_cast<int>(tt.split(para).size());
    const size_t loop_start = st.size();
    while (st.size() < loop_start + 28984) append(st, tt, para);
    std::printf("  info: B1 paragraph period=%d tokens\n", P);

    // [THINK]: legacy control flow (reference) vs W118 force-close.
    {
        const SimOut legacy = sim_think(st, Policy::Legacy);
        const SimOut neo = sim_think(st, Policy::W118);
        std::printf("  info: B1 think legacy close=+%lld anchors=%d reason=%s | w118 close=+%lld anchors=%d reason=%s\n",
                    static_cast<long long>(legacy.close_at < 0 ? -1 : legacy.close_at - static_cast<int64_t>(loop_start)),
                    legacy.anchors, legacy.reason.c_str(),
                    static_cast<long long>(neo.close_at - static_cast<int64_t>(loop_start)), neo.anchors,
                    neo.reason.c_str());
        check(neo.close_at > static_cast<int64_t>(loop_start) &&
                  neo.close_at - static_cast<int64_t>(loop_start) < 1500,
              "B1 think sim: w118 control flow force-closes in < 1,500 loop tokens");
    }
    {
        w118::ThinkHardClose hc;
        hc.configure(true, 0);
        int64_t at = -1;
        w118::HardCloseTrigger trig = w118::HardCloseTrigger::None;
        for (size_t i = 0; i < st.size(); ++i) {
            trig = hc.observe_think(st[i].id, st[i].piece);
            if (trig != w118::HardCloseTrigger::None) {
                at = static_cast<int64_t>(i + 1);
                break;
            }
        }
        const int64_t rel = at - static_cast<int64_t>(loop_start);
        std::printf("  info: B1 think close after %lld loop tokens (period=%d copies=%d)\n",
                    static_cast<long long>(rel), hc.long_period.period(), hc.long_period.copies());
        check(trig == w118::HardCloseTrigger::LongPeriodBlock, "B1 think: long_period_block trigger");
        check(at > static_cast<int64_t>(loop_start) && rel < 1500, "B1 think: caught in < 1,500 loop tokens");
        check(hc.long_period.period() == P, "B1 think: detected period == paragraph length");
    }
    // Content: ContentLongPeriodAbort hard-aborts; the legacy content guard misses it in that window.
    {
        w118::ContentLongPeriodAbort ca;
        PersistentContentLoopGuard legacy;
        legacy.allow_tool_call_latch = false;
        legacy.ws_norm_enabled = true;
        legacy.mutated_suffix_enabled = true;
        std::string content_tail;
        int64_t at = -1, legacy_at = -1;
        for (size_t i = 0; i < st.size(); ++i) {
            content_tail += st[i].piece;
            if (content_tail.size() > 2048) content_tail.erase(0, content_tail.size() - 2048);
            legacy.observe(st[i].id, st[i].piece);
            if (legacy_at < 0) {
                bool hit = legacy.ws_norm_hard_stop() || legacy.mutated_suffix_hard_stop();
                if (!hit && legacy.due_for_check()) {
                    legacy.mark_checked();
                    hit = legacy.check(content_tail);
                }
                if (hit) legacy_at = static_cast<int64_t>(i + 1);
            }
            if (at < 0 && ca.observe(st[i].id, st[i].piece, false)) at = static_cast<int64_t>(i + 1);
        }
        const int64_t rel = at - static_cast<int64_t>(loop_start);
        const int64_t lrel = legacy_at < 0 ? -1 : legacy_at - static_cast<int64_t>(loop_start);
        std::printf("  info: B1 content abort after %lld loop tokens; legacy content guard: %lld\n",
                    static_cast<long long>(rel), static_cast<long long>(lrel));
        check(at > static_cast<int64_t>(loop_start) && rel < 1500, "B1 content: hard-abort in < 1,500 loop tokens");
        check(legacy_at < 0 || lrel >= 1500, "B1 content: legacy guard does not catch it within 1,500 tokens");
        // Inside a tool call the content abort never fires.
        w118::ContentLongPeriodAbort ct;
        bool any = false;
        for (const Tk& t : st) any |= ct.observe(t.id, t.piece, /*tool_call_active=*/true);
        check(!any, "B1 content: never fires inside an active tool call");
    }
    // Exactly 2 verbatim copies (quoting) -> no trigger; periods 64..1024 sweep.
    {
        ToyTok t2;
        Lcg r2(99);
        Stream s2;
        append_random_prose(s2, t2, r2, 500);
        const std::string q = make_paragraph(r2, t2, 450);
        append(s2, t2, q);
        append(s2, t2, q);
        append_random_prose(s2, t2, r2, s2.size() + 2000);
        w118::ThinkHardClose hc;
        hc.configure(true, 0);
        w118::ContentLongPeriodAbort ca;
        bool any = false;
        for (const Tk& t : s2) {
            any |= hc.observe_think(t.id, t.piece) != w118::HardCloseTrigger::None;
            any |= ca.observe(t.id, t.piece, false);
        }
        check(!any, "B1: 2 verbatim copies (quote) -> no trigger");
    }
    for (int target : {64, 100, 200, 333, 700, 1000}) {
        ToyTok t3;
        Lcg r3(static_cast<uint64_t>(target));
        Stream s3;
        append_random_prose(s3, t3, r3, 700);
        const size_t ls = s3.size();
        const std::string p = make_paragraph(r3, t3, target);
        const int per = static_cast<int>(t3.split(p).size());
        while (s3.size() < ls + 6000) append(s3, t3, p);
        w118::ThinkHardClose hc;
        hc.configure(true, 0);
        int64_t at = -1;
        for (size_t i = 0; i < s3.size() && at < 0; ++i) {
            if (hc.observe_think(s3[i].id, s3[i].piece) == w118::HardCloseTrigger::LongPeriodBlock) {
                at = static_cast<int64_t>(i + 1) - static_cast<int64_t>(ls);
            }
        }
        char msg[160];
        const int64_t bound = std::max<int64_t>(3LL * per, per + w118::LongPeriodLoop::kThinkMinStreak) + 1;
        std::snprintf(msg, sizeof msg, "B1 sweep period=%d: caught at %lld <= %lld", per,
                      static_cast<long long>(at), static_cast<long long>(bound));
        check(per > 1024 || (at > 0 && at <= bound), msg);
    }
}

// Negative controls: real repository files and synthetic boilerplate.
std::vector<std::filesystem::path> collect_corpus(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    const std::pair<const char*, const char*> dirs[] = {
        {"nefon/include", ".hpp"}, {"nefon/csrc/nemochonk", ".cpp"}, {"nefon/csrc/tokenizer", ".cpp"},
        {"scripts", ".py"}, {"tools", ".py"}, {"docs", ".md"}, {"reports", ".md"}, {"", ".md"},
    };
    for (const auto& [d, ext] : dirs) {
        const fs::path dir = root / d;
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) continue;
        std::vector<fs::path> here;
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            if (e.is_regular_file() && e.path().extension() == ext) here.push_back(e.path());
        }
        std::sort(here.begin(), here.end());
        if (here.size() > 24) here.resize(24);
        files.insert(files.end(), here.begin(), here.end());
    }
    return files;
}

void test_negative_controls(const char* root_arg) {
    ToyTok tt;
    size_t files = 0, tokens = 0;
    int think_fp = 0, content_fp = 0;
    const std::filesystem::path root = root_arg ? root_arg : ".";
    for (const auto& f : collect_corpus(root)) {
        std::ifstream in(f, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        std::string text = ss.str();
        if (text.size() > 160000) text.resize(160000);
        Stream st;
        append(st, tt, text);
        w118::ThinkHardClose hc;
        hc.configure(true, 0);
        w118::ContentLongPeriodAbort ca;
        bool tfp = false, cfp = false;
        for (const Tk& t : st) {
            if (!tfp) {
                const auto trig = hc.observe_think(t.id, t.piece);
                if (trig != w118::HardCloseTrigger::None) {
                    tfp = true;
                    std::printf("  info: think FP in %s: %s\n", f.string().c_str(), w118::hard_close_reason(trig));
                }
            }
            if (!cfp && ca.observe(t.id, t.piece, false)) {
                cfp = true;
                std::printf("  info: content FP in %s (period=%d)\n", f.string().c_str(), ca.lp.period());
            }
        }
        think_fp += tfp ? 1 : 0;
        content_fp += cfp ? 1 : 0;
        ++files;
        tokens += st.size();
    }
    std::printf("  info: negative corpus %zu files, %zu tokens: think_fp=%d content_fp=%d\n",
                files, tokens, think_fp, content_fp);
    check(files >= 20 && tokens >= 200000, "negative corpus is non-trivial (>= 20 files, >= 200k tokens)");
    check(think_fp == 0, "negative corpus: 0 [THINK] hard-close false positives");
    check(content_fp == 0, "negative corpus: 0 content long-period false positives");

    // Synthetic boilerplate: repeated headers, near-identical C++ functions, Python loops,
    // markdown tables, rulers, indentation, zero padding.
    Lcg rng(1234);
    std::string syn;
    for (int i = 0; i < 24; ++i) {
        syn += "## Section " + std::to_string(i + 1) + "\n\n| name | value | unit |\n|---|---|---|\n";
        for (int r = 0; r < 6; ++r) {
            syn += "| " + vocab()[rng.below(static_cast<uint32_t>(vocab().size()))] + " | " +
                   std::to_string(rng.below(1000)) + " | ms |\n";
        }
        syn += "\n---\n\n";
        syn += "```cpp\nstatic int handler_" + std::to_string(i) + "(const Request& req, Response& res) {\n"
               "    if (!req.valid()) {\n        return -1;\n    }\n"
               "    for (int k = 0; k < " + std::to_string(8 + i) + "; ++k) {\n"
               "        res.values.push_back(req.values[k] * " + std::to_string(i + 2) + ");\n    }\n"
               "    return 0;\n}\n```\n\n";
        syn += "```python\nfor idx in range(" + std::to_string(i + 3) + "):\n"
               "    result_" + std::to_string(i) + ".append(compute(idx, scale=" + std::to_string(i) + "))\n"
               "    if idx % 2 == 0:\n        log.info('even %d', idx)\n```\n\n";
        syn += "0x0000000000000000 0x00000000 ================================ ------------------\n";
        syn += "        \n        \n";
    }
    Stream ss;
    append(ss, tt, syn);
    w118::ThinkHardClose hc;
    hc.configure(true, 0);
    w118::ContentLongPeriodAbort ca;
    bool any_t = false, any_c = false;
    for (const Tk& t : ss) {
        any_t |= hc.observe_think(t.id, t.piece) != w118::HardCloseTrigger::None;
        any_c |= ca.observe(t.id, t.piece, false);
    }
    std::printf("  info: synthetic boilerplate %zu tokens\n", ss.size());
    check(!any_t, "synthetic boilerplate: 0 [THINK] false positives");
    check(!any_c, "synthetic boilerplate: 0 content false positives");
}

// ---------------------------------------------------------------------------------------
// Bug B2
// ---------------------------------------------------------------------------------------
void test_bug_b2_motifs() {
    ToyTok tt;
    Lcg rng(2);
    // 2-/3-token " ?_" oscillation.
    {
        Stream st;
        append_random_prose(st, tt, rng, 400);
        const size_t ls = st.size();
        for (int k = 0; k < 2000; ++k) append(st, tt, " ?_");
        const SimOut legacy = sim_think(st, Policy::Legacy);
        const SimOut neo = sim_think(st, Policy::W118);
        std::printf("  info: B2 ' ?_' legacy close=%lld anchors=%d | w118 close=+%lld anchors=%d reason=%s\n",
                    static_cast<long long>(legacy.close_at), legacy.anchors,
                    static_cast<long long>(neo.close_at - static_cast<int64_t>(ls)), neo.anchors,
                    neo.reason.c_str());
        check(legacy.close_at < 0, "B2 ' ?_': legacy guard never closes (lexical gate)");
        check(neo.close_at > 0 && neo.close_at - static_cast<int64_t>(ls) <= 3 * 16 + 3,
              "B2 ' ?_': w118 force-close after 16 repeats");
        check(neo.anchors == 0 && neo.reason == "think_loop:short_motif", "B2 ' ?_': no spectral_anchor retry");
    }
    // Token-split variant " ?" + "_" (period 2).
    {
        w118::ShortMotifStreak m;
        int at = -1;
        for (int k = 0; k < 64 && at < 0; ++k) {
            if (m.observe(501, " ?")) at = k * 2 + 1;
            else if (m.observe(502, "_")) at = k * 2 + 2;
        }
        check(at > 0 && at <= 32 && m.period() == 2, "B2 ' ?'+'_': period-2 motif x16");
    }
    // 1-token "will will will".
    {
        Stream st;
        append_random_prose(st, tt, rng, 400);
        const size_t ls = st.size();
        for (int k = 0; k < 400; ++k) append(st, tt, " will");
        const SimOut legacy = sim_think(st, Policy::Legacy);
        const SimOut neo = sim_think(st, Policy::W118);
        std::printf("  info: B2 'will' legacy close=+%lld anchors=%d reason=%s | w118 close=+%lld anchors=%d reason=%s\n",
                    static_cast<long long>(legacy.close_at - static_cast<int64_t>(ls)), legacy.anchors,
                    legacy.reason.c_str(), static_cast<long long>(neo.close_at - static_cast<int64_t>(ls)),
                    neo.anchors, neo.reason.c_str());
        check(neo.close_at > 0 && neo.close_at - static_cast<int64_t>(ls) <= 24, "B2 'will': force-close <= 24 tokens");
        check(neo.anchors == 0, "B2 'will': no spectral_anchor retry");
    }
    // Negative: whitespace / divider / digit motifs never fire.
    {
        w118::ShortMotifStreak m;
        bool any = false;
        for (int k = 0; k < 200; ++k) any |= m.observe(1, "    ");
        m.reset();
        for (int k = 0; k < 200; ++k) any |= m.observe(2, "-");
        m.reset();
        for (int k = 0; k < 200; ++k) { any |= m.observe(3, "0"); }
        m.reset();
        for (int k = 0; k < 200; ++k) { any |= m.observe(4, "="); any |= m.observe(5, "\n"); }
        m.reset();
        for (int k = 0; k < 200; ++k) { any |= m.observe(6, ")"); any |= m.observe(7, "]"); any |= m.observe(8, "}"); }
        check(!any, "B2 negative: whitespace/divider/digit motifs -> 0 triggers");
        m.reset();
        bool fired15 = false;
        for (int k = 0; k < 15; ++k) fired15 |= m.observe(9, " will");
        check(!fired15, "B2 boundary: 15 repeats do not fire");
        check(m.observe(9, " will"), "B2 boundary: 16th repeat fires");
    }
    // Verdict: guard fired while a >= 8x motif is active -> ForceClose, not ArmAnchor.
    {
        w118::ThinkHardClose hc;
        hc.configure(true, 0);
        for (int k = 0; k < 9; ++k) { (void)hc.observe_think(77, " ?"); (void)hc.observe_think(78, "_"); }
        check(hc.on_guard_trigger(false, true, false) == w118::ThinkHardClose::Verdict::ForceClose,
              "B2 verdict: active motif skips spectral_anchor");
    }
}

// ---------------------------------------------------------------------------------------
// Bug B3
// ---------------------------------------------------------------------------------------
void test_bug_b3_safety_cap() {
    using w118::resolve_think_safety_cap;
    using w118::parse_think_safety_tokens;
    check(resolve_think_safety_cap(false, -1, nullptr, nullptr) == 16384, "B3 default 16384");
    check(resolve_think_safety_cap(true, -1, nullptr, nullptr) == 32768, "B3 persistent default 32768");
    check(resolve_think_safety_cap(false, -1, "0", nullptr) == 0, "B3 env 0 disables");
    check(resolve_think_safety_cap(true, -1, nullptr, "0") == 0, "B3 persistent env 0 disables");
    check(resolve_think_safety_cap(false, -1, "9000", "7") == 9000, "B3 env override std");
    check(resolve_think_safety_cap(true, -1, "9000", "40000") == 40000, "B3 env override persistent");
    check(resolve_think_safety_cap(false, 50000, nullptr, nullptr) == 0, "B3 explicit think_budget 50000 wins");
    check(resolve_think_safety_cap(false, 2048, "100", nullptr) == 0, "B3 explicit think_budget 2048 wins");
    check(resolve_think_safety_cap(true, 1, nullptr, nullptr) == 0, "B3 explicit think_budget 1 wins (persistent)");
    check(resolve_think_safety_cap(false, 0, nullptr, nullptr) == 16384, "B3 limit 0 (no think) -> cap unchanged");
    check(parse_think_safety_tokens("abc", 5) == 5 && parse_think_safety_tokens("-3", 5) == 5 &&
              parse_think_safety_tokens("", 5) == 5 && parse_think_safety_tokens(" 42 ", 5) == 42 &&
              parse_think_safety_tokens("99999999999999", 5) == w118::kThinkSafetyMax,
          "B3 parser: invalid->default, trim, clamp");

    ToyTok tt;
    Lcg rng(39);
    Stream st;
    append_random_prose(st, tt, rng, 58614);  // req_id=39 size, non-looping
    const SimOut legacy = sim_think(st, Policy::Legacy);
    check(legacy.close_at < 0, "B3 legacy: 58,614-token overthink never closed");
    const SimOut std_cap = sim_think(st, Policy::W118, 16384);
    const SimOut per_cap = sim_think(st, Policy::W118, 32768);
    const SimOut off_cap = sim_think(st, Policy::W118, 0);
    const SimOut cap_only = sim_think(st, Policy::W118, 16384, true, /*hardclose_enabled=*/false);
    std::printf("  info: B3 std close=%lld (%s) persistent close=%lld off close=%lld\n",
                static_cast<long long>(std_cap.close_at), std_cap.reason.c_str(),
                static_cast<long long>(per_cap.close_at), static_cast<long long>(off_cap.close_at));
    check(std_cap.close_at == 16384 && std_cap.reason == "think_safety_cap", "B3 std: force-close at exactly 16384");
    check(per_cap.close_at == 32768 && per_cap.reason == "think_safety_cap", "B3 persistent: force-close at 32768");
    check(off_cap.close_at < 0, "B3 cap 0: no close, and 0 detector false positives on 58,614 tokens");
    check(cap_only.close_at == 16384, "B3 cap works with NEFON_THINK_LOOP_HARDCLOSE=0");
    // Counter survives [THINK] re-entry within the request.
    w118::ThinkHardClose hc;
    hc.configure(true, 100);
    int64_t at = -1;
    for (int i = 0; i < 200 && at < 0; ++i) {
        if (i == 60) hc.begin_think_segment();
        if (hc.observe_think(static_cast<int64_t>(5000 + i), " tok") != w118::HardCloseTrigger::None) at = i + 1;
    }
    check(at == 100, "B3 cap counts across [THINK] re-entries");
}

// ---------------------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------------------
void test_registry() {
    const auto& specs = hf::settings::registry();
    std::set<std::string_view> seen;
    bool dup = false;
    int found = 0;
    for (const auto& s : specs) {
        const std::string_view nm(s.name ? s.name : "");
        const std::string_view dv(s.default_value ? s.default_value : "");
        if (!seen.insert(nm).second) {
            dup = true;
            std::fprintf(stderr, "duplicate setting: %.*s\n", static_cast<int>(nm.size()), nm.data());
        }
        if (nm == "NEFON_THINK_SAFETY_MAX_TOKENS") { check(dv == "16384", "registry: cap default 16384"); ++found; }
        if (nm == "NEFON_THINK_SAFETY_MAX_TOKENS_PERSISTENT") { check(dv == "32768", "registry: persistent default 32768"); ++found; }
        if (nm == "NEFON_THINK_LOOP_HARDCLOSE") { check(dv == "1", "registry: hardclose default 1"); ++found; }
    }
    check(!dup, "registry: 0 duplicate setting names");
    check(found == 3, "registry: all 3 W118-C keys registered");
    check(w118::parse_hardclose_switch(nullptr) && w118::parse_hardclose_switch("1") &&
              !w118::parse_hardclose_switch("0") && !w118::parse_hardclose_switch("OFF") &&
              !w118::parse_hardclose_switch("false"),
          "switch parser");
}

}  // namespace

int main(int argc, char** argv) {
    test_bug_a_req68();
    test_ordinal_tracker();
    test_bug_b1_req46();
    test_negative_controls(argc > 1 ? argv[1] : nullptr);
    test_bug_b2_motifs();
    test_bug_b3_safety_cap();
    test_registry();
    std::printf("test_w118_c_think_loop_hardclose_cpu: %d passed, %d failed\n", g_checks - g_fails, g_fails);
    return g_fails == 0 ? 0 : 1;
}
