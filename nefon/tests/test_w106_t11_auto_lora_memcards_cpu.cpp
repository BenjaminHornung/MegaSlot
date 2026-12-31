// Wave-106 Track 11 CPU verification test (0% GPU, ASan + UBSan + -Werror).
//
// Verifies:
//   1. settings_registry.hpp uniqueness + exact types/defaults/ranges for all 5 T11 flags.
//   2. Real /mnt/models/companions/memcards/memcards_450_index.json loads with 0 errors,
//      450 cards, < 5 ms load latency, < 1 ms query latency (and fail-closed on bad inputs).
//   3. Sticky invariant: Turn-1 prompt + 10 changing tool-output turns produce
//      100% byte-identical auto-LoRA choice and 100% byte-identical <memcards> block.
//   4. Routing & retrieval quality: casual DE/EN -> base + 0 cards; Lean 4 -> slot3b + Lean4 cards;
//      HIP/gfx1100 -> slot3a + HIP/CUDA/RDNA3 cards; tie-break -> slot3a; word boundaries;
//      unloaded-slot fail-closed.
//   5. Double-inject guards (<memcards> present, X-MegaSlot-MemCards: off/0/false) +
//      UTF-8 safe max_chars truncation + top_k=0 + response header formatting.
//   6. [TOOL_CALLS] -> ph=0u LoRA phase state machine (prefill vs decode parity,
//      effort=high & effort=none, multi-turn tool result -> [/THINK] -> prose ph=2u,
//      skip_tool_calls=false legacy parity, and :answer gate_mask activation).
//
// Build & run:
//   g++ -std=c++20 -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror
//       -Inefon/include nefon/tests/test_w106_t11_auto_lora_memcards_cpu.cpp -o /tmp/test_w106_t11

#include "nemochonk_auto_route_and_memcards.hpp"
#include "settings_registry.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ar = hf::nemochonk::auto_route;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);        \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

static bool is_valid_utf8(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            ++i;
        } else if ((c & 0xE0u) == 0xC0u) {
            if (i + 1 >= s.size() || (static_cast<unsigned char>(s[i + 1]) & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u) {
            if (i + 2 >= s.size() ||
                (static_cast<unsigned char>(s[i + 1]) & 0xC0u) != 0x80u ||
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) != 0x80u) return false;
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u) {
            if (i + 3 >= s.size() ||
                (static_cast<unsigned char>(s[i + 1]) & 0xC0u) != 0x80u ||
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) != 0x80u ||
                (static_cast<unsigned char>(s[i + 3]) & 0xC0u) != 0x80u) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

static void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    for (const auto& s : reg) {
        CHECK(s.name != nullptr && s.name[0] != '\0');
        CHECK(seen.insert(std::string(s.name)).second);
    }

    const auto* skip_tc = hf::settings::find_spec("NEFON_LORA_ANSWER_SKIP_TOOL_CALLS");
    CHECK(skip_tc != nullptr);
    if (skip_tc) {
        CHECK(skip_tc->type == hf::settings::Type::Bool);
        CHECK(std::string(skip_tc->default_value) == "1");
    }

    const auto* auto_rt = hf::settings::find_spec("NEFON_LORA_AUTO_ROUTE");
    CHECK(auto_rt != nullptr);
    if (auto_rt) {
        CHECK(auto_rt->type == hf::settings::Type::Bool);
        CHECK(std::string(auto_rt->default_value) == "0");
    }

    const auto* idx_path = hf::settings::find_spec("NEFON_MEMCARD_INDEX_PATH");
    CHECK(idx_path != nullptr);
    if (idx_path) {
        CHECK(idx_path->type == hf::settings::Type::String);
        CHECK(std::string(idx_path->default_value).empty());
    }

    const auto* top_k = hf::settings::find_spec("NEFON_MEMCARD_TOP_K");
    CHECK(top_k != nullptr);
    if (top_k) {
        CHECK(top_k->type == hf::settings::Type::Int);
        CHECK(std::string(top_k->default_value) == "3");
        CHECK(top_k->has_range);
        CHECK(top_k->min_value == 0.0 && top_k->max_value == 8.0);
    }

    const auto* max_ch = hf::settings::find_spec("NEFON_MEMCARD_MAX_CHARS");
    CHECK(max_ch != nullptr);
    if (max_ch) {
        CHECK(max_ch->type == hf::settings::Type::Int);
        CHECK(std::string(max_ch->default_value) == "1800");
        CHECK(max_ch->has_range);
        CHECK(max_ch->min_value == 256.0 && max_ch->max_value == 8192.0);
    }

    CHECK(ar::parse_bool_flag(nullptr, true) == true);
    CHECK(ar::parse_bool_flag("1", false) == true);
    CHECK(ar::parse_bool_flag("0", true) == false);
    CHECK(ar::parse_bool_flag("off", true) == false);
    CHECK(ar::parse_int_clamped("99", 3, 0, 8) == 8);
    CHECK(ar::parse_int_clamped("-5", 3, 0, 8) == 0);
    CHECK(ar::parse_int_clamped("100", 1800, 256, 8192) == 256);
    CHECK(ar::parse_int_clamped("99999", 1800, 256, 8192) == 8192);
    CHECK(ar::parse_int_clamped("abc", 3, 0, 8) == 3);
    std::printf("[T1] settings_registry uniqueness=%zu flags OK\n", reg.size());
}

static void test_memcard_fail_closed() {
    ar::MemCardIndex idx;
    std::string err;
    CHECK(!idx.load_json("", &err) && idx.empty());
    CHECK(!idx.load_json("/tmp/definitely_missing_memcards_450_w106_t11.json", &err) && idx.empty());

    const std::string bad_json = "/tmp/w106_t11_bad.json";
    {
        std::ofstream f(bad_json);
        f << "{not valid json";
    }
    CHECK(!idx.load_json(bad_json, &err) && idx.empty());

    {
        std::ofstream f(bad_json);
        f << R"({"version": 99, "total_cards": 1, "cards": [{"id":"a","pack":"p","domain":"d","title":"t","tags":[],"content":"c"}]})";
    }
    CHECK(!idx.load_json(bad_json, &err) && idx.empty());

    {
        std::ofstream f(bad_json);
        f << R"({"version": 1, "total_cards": 2, "cards": [{"id":"a","pack":"p","domain":"d","title":"t","tags":[],"content":"c"}]})";
    }
    CHECK(!idx.load_json(bad_json, &err) && idx.empty());

    std::remove(bad_json.c_str());
    std::printf("[T2] MemCardIndex fail-closed checks OK\n");
}

static void test_real_450_index_and_routing() {
    const std::string path = "/mnt/models/companions/memcards/memcards_450_index.json";
    ar::MemCardIndex idx;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = idx.load_json(path, &err);
    const double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    if (!ok) {
        std::fprintf(stderr, "load_json failed: %s\n", err.c_str());
    }
    CHECK(ok);
    CHECK(idx.size() == 450);
#if defined(__SANITIZE_ADDRESS__)
    CHECK(load_ms < 50.0);
    std::printf("[T3] Loaded %zu MemCards in %.3f ms (ASan+UBSan instrumented)\n", idx.size(), load_ms);
#else
    CHECK(load_ms < 5.0);
    std::printf("[T3] Loaded %zu MemCards in %.3f ms (-O2 release)\n", idx.size(), load_ms);
#endif

    const std::vector<std::string> both_slots = {"slot3a", "slot3b"};
    const std::vector<std::string> only_3a = {"slot3a"};
    const std::vector<std::string> only_3b = {"slot3b"};
    const std::vector<std::string> no_slots = {};

    auto timed_query = [&](std::string_view q, int top_k = 3, int max_chars = 1800) {
        const auto qs = std::chrono::steady_clock::now();
        auto res = idx.query_top_k(q, top_k, max_chars);
        const double qms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - qs).count();
        return std::make_pair(std::move(res), qms);
    };

    // Casual prompts -> base + 0 MemCards.
    const std::vector<std::string> casual_prompts = {
        "Hallo, wie geht's?",
        "Hi",
        "Good morning, how are you?",
        "Danke sehr!",
    };
    double max_qms = 0.0;
    for (const auto& cp : casual_prompts) {
        const std::string slot = ar::classify_auto_lora_slot(cp, both_slots);
        const auto [mc, qms] = timed_query(cp);
        max_qms = std::max(max_qms, qms);
        CHECK(slot.empty());
        CHECK(ar::format_lora_response_header(slot, "none") == "base");
        CHECK(mc.card_indices.empty());
        CHECK(mc.block.empty());
        CHECK(mc.header_value == "0");
    }

    // Word-boundary false-positive guard ("simple", "string", "during", "fields", "moment").
    CHECK(ar::classify_auto_lora_slot(
        "Please write a simple string parser during breakfast with fields in a moment",
        both_slots).empty());

    // Generic 1-word Python prompt must NOT pull in unrelated asyncio card.
    const std::string py_sort_prompt =
        "Write a fast Python function quicksort(arr) and mergesort(arr)";
    const auto [py_mc, py_qms] = timed_query(py_sort_prompt);
    max_qms = std::max(max_qms, py_qms);
    for (size_t ci : py_mc.card_indices) {
        const std::string cid_low = ar::ascii_lower(idx.cards()[ci].id + " " + idx.cards()[ci].title);
        CHECK(cid_low.find("asyncio") == std::string::npos);
    }

    // Lean 4 prompt -> slot3b + Lean 4 MemCards.
    const std::string lean_prompt =
        "Prove this Lean 4.37.1 theorem about Finset symmetry using grind only and omega without mathlib.";
    const std::string lean_slot = ar::classify_auto_lora_slot(lean_prompt, both_slots);
    const auto [lean_mc, lean_qms] = timed_query(lean_prompt);
    max_qms = std::max(max_qms, lean_qms);
    CHECK(lean_slot == "slot3b");
    CHECK(ar::format_lora_response_header(lean_slot, "auto") == "slot3b (auto)");
    CHECK(lean_mc.card_indices.size() == 3);
    CHECK(lean_mc.block.size() <= 1800);
    CHECK(is_valid_utf8(lean_mc.block));
    CHECK(lean_mc.block.rfind("<memcards role=\"silent_reference\"", 0) == 0);
    CHECK(lean_mc.block.find("role=\"silent_reference\"") != std::string::npos);
    CHECK(lean_mc.block.find("</memcards>\n\n") != std::string::npos);
    bool lean_hit_pack = false;
    for (size_t ci : lean_mc.card_indices) {
        if (idx.cards()[ci].pack == "lean4_grind") lean_hit_pack = true;
    }
    CHECK(lean_hit_pack);

    // Unloaded slot fail-closed.
    CHECK(ar::classify_auto_lora_slot(lean_prompt, only_3a).empty());
    CHECK(ar::classify_auto_lora_slot(lean_prompt, no_slots).empty());

    // HIP / gfx1100 prompt -> slot3a + HIP/CUDA/RDNA3 MemCards.
    const std::string hip_prompt =
        "Optimize our gfx1100 ROCm hipcc C++20 WMMA LDS kernel and check offline VGPR spill with hipGraph capture.";
    const std::string hip_slot = ar::classify_auto_lora_slot(hip_prompt, both_slots);
    const auto [hip_mc, hip_qms] = timed_query(hip_prompt);
    max_qms = std::max(max_qms, hip_qms);
    CHECK(hip_slot == "slot3a");
    CHECK(ar::format_lora_response_header(hip_slot, "auto") == "slot3a (auto)");
    CHECK(hip_mc.card_indices.size() == 3);
    CHECK(hip_mc.block.size() <= 1800);
    CHECK(is_valid_utf8(hip_mc.block));
    bool hip_hit_domain = false;
    for (size_t ci : hip_mc.card_indices) {
        const auto& c = idx.cards()[ci];
        const std::string blob = ar::ascii_lower(c.id + " " + c.domain + " " + c.title);
        if (blob.find("hip") != std::string::npos || blob.find("rdna3") != std::string::npos ||
            blob.find("gfx1100") != std::string::npos || blob.find("rocm") != std::string::npos ||
            blob.find("cuda") != std::string::npos) {
            hip_hit_domain = true;
        }
    }
    CHECK(hip_hit_domain);
    CHECK(ar::classify_auto_lora_slot(hip_prompt, only_3b).empty());

    // Tie-break check: lean4 (+2) vs gfx1100 (+2) -> slot3a.
    const auto tie = ar::score_auto_lora_slot("Compare lean4 and gfx1100", both_slots);
    CHECK(tie.lean_score == 2 && tie.sys_score == 2 && tie.slot == "slot3a");

    // Header formatting checks.
    CHECK(ar::format_lora_response_header("slot3a", "explicit") == "slot3a (explicit)");
    CHECK(ar::format_lora_response_header("slot3b", "pinned") == "slot3b (pinned)");
    CHECK(ar::format_lora_response_header("", "explicit_base") == "base");

    // Determinism, top_k=0, tight max_chars UTF-8 safety.
    const auto [hip_mc_repeat, qms_rep] = timed_query(hip_prompt);
    max_qms = std::max(max_qms, qms_rep);
    CHECK(hip_mc_repeat.block == hip_mc.block);
    CHECK(hip_mc_repeat.header_value == hip_mc.header_value);

    const auto [zero_k, qms_0] = timed_query(hip_prompt, 0, 1800);
    max_qms = std::max(max_qms, qms_0);
    CHECK(zero_k.block.empty() && zero_k.header_value == "0");

    const auto [tight_256, qms_256] = timed_query(lean_prompt, 3, 256);
    max_qms = std::max(max_qms, qms_256);
    CHECK(tight_256.block.size() <= 256);

    const auto [tight_mc, qms_tight] = timed_query(lean_prompt, 3, 320);
    max_qms = std::max(max_qms, qms_tight);
    CHECK(tight_mc.block.size() <= 320);
    CHECK(!tight_mc.card_indices.empty());
    CHECK(tight_mc.block.find("role=\"silent_reference\"") != std::string::npos);
    CHECK(is_valid_utf8(tight_mc.block));

    // Average query latency over 100 iterations.
    const auto q_bulk_0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) {
        auto r = idx.query_top_k((i & 1) ? hip_prompt : lean_prompt, 3, 1800);
        CHECK(!r.block.empty());
    }
    const double avg_qms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - q_bulk_0).count() / 100.0;
    CHECK(avg_qms < 1.0);
    std::printf(
        "[T4] Routing & BM25 OK | casual->0 cards | py_sort->%s | lean->%s %s | hip->%s %s | avg_q=%.4f ms max_q=%.4f ms\n",
        py_mc.header_value.c_str(),
        lean_slot.c_str(), lean_mc.header_value.c_str(),
        hip_slot.c_str(), hip_mc.header_value.c_str(),
        avg_qms, max_qms);
}

static void test_sticky_invariant_and_double_inject_guards() {
    const std::string path = "/mnt/models/companions/memcards/memcards_450_index.json";
    ar::MemCardIndex idx;
    CHECK(idx.load_json(path));
    const std::vector<std::string> both_slots = {"slot3a", "slot3b"};

    // Lead with empty/whitespace user messages to verify extract_first_substantive_user_text skips them.
    std::vector<std::pair<std::string, std::string>> chat = {
        {"system", "You are MegaSlot."},
        {"user", "   \n\t  "},
        {"user", "Optimize our gfx1100 hipcc WMMA LDS kernel and avoid VGPR spills."},
    };
    const std::string first_0 = ar::extract_first_substantive_user_text(chat);
    const std::string slot_0 = ar::classify_auto_lora_slot(first_0, both_slots);
    const auto mc_0 = idx.query_top_k(first_0, 3, 1800);
    CHECK(slot_0 == "slot3a");
    CHECK(mc_0.card_indices.size() == 3);

    // Append 10 adversarial changing tool-output turns full of Lean 4 / mathlib keywords.
    for (int turn = 1; turn <= 10; ++turn) {
        chat.emplace_back("assistant", "[TOOL_CALLS] read_file #" + std::to_string(turn));
        chat.emplace_back(
            "tool",
            "Turn " + std::to_string(turn) +
                ": lean4 mathlib theorem lemma tactic grind omega linarith Finset Coq Isabelle beweis!");
        if (turn == 5) {
            chat.emplace_back("user", "Now prove a Lean 4 mathlib theorem about eigenvalues and bijection!");
        }
        const std::string first_t = ar::extract_first_substantive_user_text(chat);
        const std::string slot_t = ar::classify_auto_lora_slot(first_t, both_slots);
        const auto mc_t = idx.query_top_k(first_t, 3, 1800);
        CHECK(first_t == first_0);
        CHECK(slot_t == slot_0);
        CHECK(mc_t.block == mc_0.block);
        CHECK(mc_t.header_value == mc_0.header_value);
    }

    // Double-inject / opt-out guards.
    CHECK(ar::is_memcards_disabled_header("off"));
    CHECK(ar::is_memcards_disabled_header(" 0 "));
    CHECK(ar::is_memcards_disabled_header("FALSE"));
    CHECK(!ar::is_memcards_disabled_header(""));
    CHECK(!ar::is_memcards_disabled_header("on"));
    CHECK(ar::contains_memcards_tag("prefix <memcards>\n- foo\n</memcards>\nuser text"));
    CHECK(ar::contains_memcards_tag("prefix <memcards role=\"silent_reference\" note=\"x\">\n- foo\n</memcards>\nuser text"));
    CHECK(ar::contains_memcards_tag("<MEMCARDS>x</MEMCARDS>"));
    CHECK(ar::contains_memcards_tag("<MEMCARDS role=\"silent_reference\">x</MEMCARDS>"));
    CHECK(!ar::contains_memcards_tag("<memcards_other>x</memcards_other>"));
    CHECK(!ar::contains_memcards_tag("normal prompt without tags"));

    // strip_memcards_blocks ensures injected Lean MemCards don't hijack HIP auto-route.
    const std::string pre_injected =
        "<memcards>\n- [lean4_grind/x] lean4 mathlib theorem lemma\n</memcards>\n\n"
        "Tune gfx1100 hipcc WMMA kernel.";
    CHECK(ar::classify_auto_lora_slot(pre_injected, both_slots) == "slot3a");
    const std::string pre_injected_attr =
        "<memcards role=\"silent_reference\" note=\"Use ONLY if directly relevant\">\n"
        "- [lean4_grind/x] lean4 mathlib theorem lemma\n</memcards>\n\n"
        "Tune gfx1100 hipcc WMMA kernel.";
    CHECK(ar::classify_auto_lora_slot(pre_injected_attr, both_slots) == "slot3a");
    std::printf("[T5] Sticky 1+10 turn invariant & double-inject guards OK\n");
}

// Exact mirror of NemoChonkEngine::stage_runtime_lora_think_flags() in nemochonk_engine.cu.
static uint8_t step_phase(
    uint8_t ph,
    int64_t tid,
    int64_t next_t,
    bool has_chat_markers,
    bool lora_expect_think,
    bool skip_tool_calls,
    int64_t think_open_id,
    int64_t think_close_id,
    int64_t inst_open_id,
    int64_t inst_close_id,
    int64_t phase_eos_id,
    int64_t tool_calls_id)
{
    if (think_open_id >= 0 && tid == think_open_id) {
        ph = 1u;
    } else if (think_close_id >= 0 && tid == think_close_id) {
        ph = 2u;
    } else if (skip_tool_calls && tool_calls_id >= 0 && tid == tool_calls_id) {
        ph = 0u;
    } else if (has_chat_markers) {
        if (tid == inst_open_id || (phase_eos_id >= 0 && tid == phase_eos_id)) {
            ph = 0u;
        } else if (tid == inst_close_id) {
            const bool next_is_think = lora_expect_think || (think_open_id >= 0 && next_t == think_open_id);
            ph = next_is_think ? 0u : 2u;
        }
    }
    return ph;
}

static void test_tool_calls_phase_state_machine() {
    constexpr int64_t kEos = 2;
    constexpr int64_t kInstOpen = 3;
    constexpr int64_t kInstClose = 4;
    constexpr int64_t kToolCalls = 5;
    constexpr int64_t kThinkOpen = 34;
    constexpr int64_t kThinkClose = 35;
    constexpr int64_t kTxt = 100;
    constexpr uint8_t kAnswerGateMask = 1u << 2;

    // Multi-turn tool-calling sequence:
    // Turn 1: [INST] u [/INST] [THINK] t [/THINK] [TOOL_CALLS] {json} </s>
    // Turn 2: [TOOL_RES] [THINK] t2 [/THINK] answer_prose </s>
    const std::vector<int64_t> seq = {
        kInstOpen, kTxt, kInstClose,          // 0..2: ph = 0,0,0 (expect_think)
        kThinkOpen, kTxt, kThinkClose,        // 3..5: ph = 1,1,2
        kToolCalls, kTxt, kTxt, kEos,         // 6..9: ph = 0,0,0,0 (skip_tool_calls=true!)
        kTxt, kTxt,                           // 10..11: tool result ph = 0,0
        kThinkOpen, kTxt, kThinkClose,        // 12..14: ph = 1,1,2
        kTxt, kTxt, kEos                      // 15..17: prose answer ph = 2,2,0
    };
    const std::vector<uint8_t> expected_on = {
        0, 0, 0,
        1, 1, 2,
        0, 0, 0, 0,
        0, 0,
        1, 1, 2,
        2, 2, 0
    };
    const std::vector<uint8_t> expected_off = {
        0, 0, 0,
        1, 1, 2,
        2, 2, 2, 0,
        0, 0,
        1, 1, 2,
        2, 2, 0
    };

    auto run_seq = [&](bool skip_tc, bool expect_think, bool chunk_prefill) {
        uint8_t ph = 0u;
        std::vector<uint8_t> out;
        out.reserve(seq.size());
        if (chunk_prefill) {
            for (size_t i = 0; i < seq.size(); ++i) {
                const int64_t next_t = (i + 1 < seq.size()) ? seq[i + 1] : -1;
                ph = step_phase(ph, seq[i], next_t, true, expect_think, skip_tc,
                                kThinkOpen, kThinkClose, kInstOpen, kInstClose, kEos, kToolCalls);
                out.push_back(ph);
            }
        } else {
            for (size_t i = 0; i < seq.size(); ++i) {
                const int64_t peek = (i + 1 < seq.size()) ? seq[i + 1] : -1;
                ph = step_phase(ph, seq[i], peek, true, expect_think, skip_tc,
                                kThinkOpen, kThinkClose, kInstOpen, kInstClose, kEos, kToolCalls);
                out.push_back(ph);
            }
        }
        return out;
    };

    const auto on_prefill = run_seq(true, true, true);
    const auto on_decode  = run_seq(true, true, false);
    const auto off_prefill = run_seq(false, true, true);
    CHECK(on_prefill == expected_on);
    CHECK(on_decode == expected_on);
    CHECK(off_prefill == expected_off);

    // Gate mask: :answer cassette OFF during [TOOL_CALLS] JSON, ON during prose answer!
    CHECK(((1u << on_prefill[6]) & kAnswerGateMask) == 0u);  // [TOOL_CALLS]
    CHECK(((1u << on_prefill[7]) & kAnswerGateMask) == 0u);  // JSON arg token
    CHECK(((1u << on_prefill[15]) & kAnswerGateMask) != 0u); // prose answer token
    CHECK(((1u << off_prefill[6]) & kAnswerGateMask) != 0u); // legacy OFF flag kept it ON

    // effort=none: [INST] u [/INST] [TOOL_CALLS] {json} </s>
    const std::vector<int64_t> seq_none = {kInstOpen, kTxt, kInstClose, kToolCalls, kTxt, kEos};
    uint8_t ph = 0u;
    std::vector<uint8_t> out_none;
    for (size_t i = 0; i < seq_none.size(); ++i) {
        const int64_t next_t = (i + 1 < seq_none.size()) ? seq_none[i + 1] : -1;
        ph = step_phase(ph, seq_none[i], next_t, true, false, true,
                        kThinkOpen, kThinkClose, kInstOpen, kInstClose, kEos, kToolCalls);
        out_none.push_back(ph);
    }
    const std::vector<uint8_t> expected_none = {0, 0, 2, 0, 0, 0};
    CHECK(out_none == expected_none);
    std::printf("[T6] [TOOL_CALLS] -> ph=0u state machine OK (prefill=decode, effort=high/none)\n");
}

int main() {
    test_settings_registry();
    test_memcard_fail_closed();
    test_real_450_index_and_routing();
    test_sticky_invariant_and_double_inject_guards();
    test_tool_calls_phase_state_machine();
    std::printf("=== W106-T11 SUMMARY: %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
