// CPU-only unit tests & microbenchmarks for CH-DSG + SAM-Branch SpecDec
// (`include/nemochonk_ch_dsg_sam.hpp`). Zero GPU / CUDA / HIP dependency.
//
// Compile & run (plain + ASan/UBSan):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude tests/test_ch_dsg_sam_cpu.cpp -o /tmp/test_ch_dsg_sam
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -Iinclude tests/test_ch_dsg_sam_cpu.cpp -o /tmp/test_ch_dsg_sam_asan

#include "nemochonk_ch_dsg_sam.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

using namespace hf::nemochonk::ch_dsg;

namespace {

int g_tests_run = 0;
int g_tests_failed = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_tests_failed;                                                            \
            return;                                                                      \
        }                                                                                \
    } while (0)

#define RUN_TEST(fn)                                                                     \
    do {                                                                                 \
        const int before = g_tests_failed;                                               \
        ++g_tests_run;                                                                   \
        fn();                                                                            \
        if (g_tests_failed == before) {                                                  \
            std::printf("[PASS] %s\n", #fn);                                             \
        } else {                                                                         \
            std::printf("[FAIL] %s\n", #fn);                                             \
        }                                                                                \
    } while (0)

// Simple deterministic SplitMix64 PRNG for synthetic traces & benchmarks.
uint64_t next_u64(uint64_t& s) noexcept {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// ---------------------------------------------------------------------------
// 1. Opt-in env toggles
// ---------------------------------------------------------------------------
void test_env_toggles_default_off() {
    CHECK(!parse_optin_bool(nullptr));
    CHECK(!parse_optin_bool(""));
    CHECK(!parse_optin_bool("0"));
    CHECK(!parse_optin_bool("false"));
    CHECK(!parse_optin_bool("off"));
    CHECK(parse_optin_bool("1"));
    CHECK(parse_optin_bool("true"));
    CHECK(parse_optin_bool("ON"));
    CHECK(parse_optin_bool("Yes"));

    CHECK(!sam_branch_spec_env_enabled("0"));
    CHECK(sam_branch_spec_env_enabled("1"));
    CHECK(!ch_dsg_env_enabled("0"));
    CHECK(ch_dsg_env_enabled("1"));
}

// ---------------------------------------------------------------------------
// 2. LiveByteSAM exactness on code files (substring, suffix match, recency)
// ---------------------------------------------------------------------------
void test_live_byte_sam_code_exactness() {
    const std::string code =
        "// nefon/csrc/nemochonk/nemochonk_engine.cu\n"
        "void exl3_moe_verify_kernel(int M, int K) {\n"
        "    int stride = 128;\n"
        "    launch_exl3_moe_w1(M, K, stride);\n"
        "}\n"
        "void exl3_moe_verify_kernel_v2(int M, int K) {\n"
        "    int stride = 256;\n"
        "    launch_exl3_moe_w2(M, K, stride);\n"
        "}\n";

    LiveByteSAM sam;
    sam.build(code);
    CHECK(!sam.empty());
    CHECK(sam.corpus_size() == code.size());
    CHECK(sam.memory_bytes() <= sam.max_ram_bytes());

    // Exact substring existence & typo rejection
    CHECK(sam.contains("nefon/csrc/nemochonk/nemochonk_engine.cu"));
    CHECK(!sam.contains("nemo/csrc/nemochonk/nemochonk_engine.cu"));
    CHECK(!sam.contains("nemo/csrc"));
    CHECK(sam.contains("exl3_moe_verify_kernel"));
    CHECK(!sam.contains("ex3_moe_"));
    CHECK(!sam.contains("exl3_moe_w3"));

    // Longest suffix match + frequency + recency tie-break
    int32_t st = 0;
    int32_t ep = -1;
    uint32_t freq = 0;
    const int ml = sam.longest_suffix_match("xxx_int stride = ", &st, &ep, &freq);
    CHECK(ml == static_cast<int>(std::string_view("int stride = ").size()));
    CHECK(freq == 2u);
    const size_t second_pos = code.rfind("int stride = ");
    CHECK(second_pos != std::string::npos);
    CHECK(ep == static_cast<int32_t>(second_pos + std::string_view("int stride = ").size() - 1));

    // Continuation must pick the MOST RECENT occurrence ("256;", not "128;")!
    std::string cont;
    int matched = 0;
    const int got = sam.query_continuation("    int stride = ", 6, 8, cont, &matched);
    CHECK(got >= 4);
    CHECK(matched >= 12);
    CHECK(cont.rfind("256;", 0) == 0);
}

// ---------------------------------------------------------------------------
// 3. LiveByteSAM cross-file sentinel isolation & old_string typo rejection
// ---------------------------------------------------------------------------
void test_live_byte_sam_old_string_grounding() {
    LiveByteSAM sam;
    sam.append("const char* path = \"nefon/csrc/nemochonk/nemochonk_engine.cu\";\n"
               "void exl3_moe_dispatch(int* worklist) {\n"
               "    return;\n"
               "}\n",
               /*insert_separator=*/true);
    sam.append("int second_file_anchor = 42;\n", /*insert_separator=*/true);

    // Must never bridge across the 0x00 sentinel between file 1 and file 2!
    CHECK(sam.contains("}\n"));
    CHECK(sam.contains("int second_file_anchor"));
    CHECK(!sam.contains("}\nint second_file_anchor"));

    // Top-K typo rejection on `old_string` prefix "ne" -> allows "fon/csrc", rejects "mo/csrc"!
    const TokenCandidate cands_path[] = {
        {101, "mo/csrc"},
        {102, "fon/csrc"},
        {103, "fon/include"},
        {104, "fon/csrc/nemochonk\""},
    };
    MaskResult mr = sam.mask_topk_candidates("ne", cands_path, 4, /*json_string_mode=*/true);
    CHECK(mr.should_mask);
    CHECK(!mr.used_full_vocab_fallback);
    CHECK((mr.topk_allowed_bits & (1ULL << 0)) == 0);  // "mo/csrc" rejected!
    CHECK((mr.topk_allowed_bits & (1ULL << 1)) != 0);  // "fon/csrc" allowed!
    CHECK((mr.topk_allowed_bits & (1ULL << 2)) == 0);  // "fon/include" rejected!
    CHECK((mr.topk_allowed_bits & (1ULL << 3)) != 0);  // closing quote after valid substring allowed!
    CHECK(mr.allowed_count == 2);

    // Top-K typo rejection on `old_string` prefix "ex" -> allows "l3_moe_", rejects "3_moe_"!
    const TokenCandidate cands_sym[] = {
        {201, "3_moe_"},
        {202, "l3_moe_"},
        {203, "l3_moe_dispatch"},
        {204, "l2_moe_"},
    };
    MaskResult mr2 = sam.mask_topk_candidates("ex", cands_sym, 4, /*json_string_mode=*/true);
    CHECK(mr2.should_mask);
    CHECK((mr2.topk_allowed_bits & (1ULL << 0)) == 0);  // "3_moe_" rejected!
    CHECK((mr2.topk_allowed_bits & (1ULL << 1)) != 0);  // "l3_moe_" allowed!
    CHECK((mr2.topk_allowed_bits & (1ULL << 2)) != 0);  // "l3_moe_dispatch" allowed!
    CHECK((mr2.topk_allowed_bits & (1ULL << 3)) == 0);  // "l2_moe_" rejected!
    CHECK(mr2.allowed_count == 2);

    // JSON multi-token escape sequence (`\` at end of prefix, `n` at start of next token)!
    const TokenCandidate cands_esc[] = {
        {301, "n    return;"},
        {302, "t    return;"},
        {303, "n    bogus;"},
    };
    MaskResult mr3 = sam.mask_topk_candidates(
        "void exl3_moe_dispatch(int* worklist) {\\", cands_esc, 3, /*json_string_mode=*/true);
    CHECK(mr3.should_mask);
    CHECK((mr3.topk_allowed_bits & (1ULL << 0)) != 0);  // \n followed by "    return;" valid!
    CHECK((mr3.topk_allowed_bits & (1ULL << 1)) == 0);  // \t not in file!
    CHECK((mr3.topk_allowed_bits & (1ULL << 2)) == 0);  // "    bogus;" not in file!
}

// ---------------------------------------------------------------------------
// 4. LiveByteSAM RAM cap & sliding-window compaction
// ---------------------------------------------------------------------------
void test_live_byte_sam_memory_cap() {
    constexpr size_t kCap = 64u * 1024u;  // strict 64 KiB cap
    LiveByteSAM sam(kCap);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int chunk = 0; chunk < 40; ++chunk) {
        std::string s;
        s.reserve(256);
        for (int i = 0; i < 256; ++i) {
            s.push_back(static_cast<char>('a' + (next_u64(rng) % 26)));
        }
        sam.append(s, false);
        CHECK(sam.memory_bytes() <= kCap);
    }
    CHECK(sam.compaction_count() > 0);
    // Most recent snippet must still be retained in the active window!
    sam.append("UNIQUE_RECENT_ANCHOR_987654321", true);
    CHECK(sam.memory_bytes() <= kCap);
    CHECK(sam.contains("UNIQUE_RECENT_ANCHOR_987654321"));
}

// ---------------------------------------------------------------------------
// 5. LiveTokenSAM exactness, recency preference & incremental extend()
// ---------------------------------------------------------------------------
void test_live_token_sam_specdec_exactness() {
    // Simulated C++ / JSON token stream with repeated patterns and updated values.
    // Pattern A: [10, 20, 30, 40, 50] -> first followed by [101, 102, 103, 104],
    //                                 -> second followed by [201, 202, 203, 204].
    const std::vector<int32_t> stream = {
        1, 2, 3,
        10, 20, 30, 40, 50, 101, 102, 103, 104,
        7, 8, 9,
        10, 20, 30, 40, 50, 201, 202, 203, 204,
        77, 78, 79,
    };

    LiveTokenSAM sam;
    sam.build(stream);
    CHECK(sam.corpus_size() == stream.size());
    CHECK(sam.memory_bytes() <= sam.max_ram_bytes());

    // Query tail matching Pattern A (length 5 >= min_match_len=4) -> prefers MOST RECENT [201..204]!
    const int32_t tail1[] = {999, 10, 20, 30, 40, 50};
    int32_t draft[8] = {};
    int match_len = 0;
    int dk = sam.query_continuation(tail1, 6, /*min_match_len=*/4, /*max_draft_k=*/4, draft, &match_len);
    CHECK(dk == 4);
    CHECK(match_len == 5);
    CHECK(draft[0] == 201 && draft[1] == 202 && draft[2] == 203 && draft[3] == 204);

    // min_match_len=4 must reject a 3-token match!
    const int32_t short_tail[] = {888, 30, 40, 50};
    dk = sam.query_continuation(short_tail, 4, /*min_match_len=*/4, /*max_draft_k=*/4, draft, &match_len);
    CHECK(dk == 0);
    CHECK(match_len == 0);

    // Same tail with min_match_len=3 succeeds!
    dk = sam.query_continuation(short_tail, 4, /*min_match_len=*/3, /*max_draft_k=*/4, draft, &match_len);
    CHECK(dk == 4);
    CHECK(match_len == 3);
    CHECK(draft[0] == 201);

    // Incremental extend() during decode: extend Pattern A onto the very tip of corpus_,
    // then query with Pattern A -> must skip self-match at corpus_.size()-1 via prev_endpos
    // and still return [201, 202, 203, 204]!
    for (int32_t t : {10, 20, 30, 40, 50}) {
        sam.extend(t);
    }
    const int32_t self_tail[] = {79, 10, 20, 30, 40, 50};
    dk = sam.query_continuation(self_tail, 6, /*min_match_len=*/4, /*max_draft_k=*/4, draft, &match_len);
    CHECK(dk == 4);
    CHECK(match_len == 5);
    CHECK(draft[0] == 201 && draft[1] == 202 && draft[2] == 203 && draft[3] == 204);

    // Now extend [301, 302, 303, 304, 99, 10, 20, 30, 40, 50] -> newest continuation must become [301..304]!
    for (int32_t t : {301, 302, 303, 304, 99, 10, 20, 30, 40, 50}) {
        sam.extend(t);
    }
    const int32_t tail3[] = {99, 10, 20, 30, 40, 50};
    dk = sam.query_continuation(tail3, 6, /*min_match_len=*/4, /*max_draft_k=*/4, draft, &match_len);
    CHECK(dk == 4);
    CHECK(match_len == 5);
    CHECK(draft[0] == 301 && draft[1] == 302 && draft[2] == 303 && draft[3] == 304);

    // Verify state_view reports exact freq (Pattern A occurred 4 times!)
    const int32_t pat_a[] = {10, 20, 30, 40, 50};
    const int32_t st_a = sam.walk_from_root(pat_a, 5);
    CHECK(st_a > 0);
    const SamStateView sv = sam.state_view(st_a);
    CHECK(sv.len >= 5);
    CHECK(sv.freq == 4u);
}

// ---------------------------------------------------------------------------
// 6. LiveTokenSAM sync(vector<int64_t>), memory cap & degenerate repetition
// ---------------------------------------------------------------------------
void test_live_token_sam_sync_and_cap() {
    // 6a) sync() with int64_t history matches PromptSuffixIndex contract
    std::vector<int64_t> hist = {5, 6, 7, 8, 9, 10, 11, 12, 99, 5, 6, 7, 8};
    LiveTokenSAM sam;
    sam.build(hist);
    int32_t draft[6] = {};
    int mlen = 0;
    int dk = sam.query_continuation_i64(hist.data(), hist.size(), 4, 4, draft, &mlen);
    CHECK(dk == 4);
    CHECK(mlen == 4);
    CHECK(draft[0] == 9 && draft[1] == 10 && draft[2] == 11 && draft[3] == 12);

    hist.push_back(9);
    hist.push_back(10);
    sam.sync(hist);
    dk = sam.query_continuation_i64(hist.data(), hist.size(), 4, 4, draft, &mlen);
    CHECK(dk == 4);
    CHECK(mlen == 6);
    CHECK(draft[0] == 11 && draft[1] == 12 && draft[2] == 99 && draft[3] == 5);

    // 6b) Strict memory cap enforcement under 50,000 streamed tokens into 128 KiB cap
    constexpr size_t kCap = 128u * 1024u;
    LiveTokenSAM capped(kCap);
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < 50000; ++i) {
        capped.extend(static_cast<int32_t>(next_u64(rng) % 4096));
        if ((i & 255) == 0) {
            CHECK(capped.memory_bytes() <= kCap);
        }
    }
    CHECK(capped.memory_bytes() <= kCap);
    CHECK(capped.compaction_count() > 0);

    // 6c) Degenerate repetitive input (must stay O(N) and never blow up!)
    LiveTokenSAM rep(128u * 1024u);
    for (int i = 0; i < 4000; ++i) rep.extend(42);
    const int32_t rep_tail[] = {42, 42, 42, 42, 42};
    dk = rep.query_continuation(rep_tail, 5, 4, 4, draft, &mlen);
    CHECK(dk == 4);
    CHECK(mlen == 5);
    CHECK(draft[0] == 42 && draft[3] == 42);
}

// ---------------------------------------------------------------------------
// 7. ContextByteTrie path & function-name grounding, fallback & fail-open
// ---------------------------------------------------------------------------
void test_context_byte_trie_grounding_and_failopen() {
    const std::string_view available_tools = R"([
        {"type":"function","function":{"name":"read_file","parameters":{"properties":{"path":{"type":"string"}}}}},
        {"type":"function","function":{"name":"edit_file","parameters":{"properties":{"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"}}}}},
        {"type":"function","function":{"name":"write_file","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}
    ])";

    const std::string list_out =
        "nefon/csrc/nemochonk/nemochonk_engine.cu\n"
        "nefon/csrc/nemochonk/nemochonk_http_server.cpp\n"
        "nefon/include/nemochonk_ch_dsg_sam.hpp\n"
        "nefon/include/settings_registry.hpp:42:10: note\n";

    const std::string file_body =
        "namespace hf::nemochonk {\n"
        "void exl3_moe_verify_fused(int M) { /* nefon/csrc/nemochonk/nemochonk_engine.cu */ }\n"
        "}\n";

    const ToolOutputSpan spans[] = {
        {list_out, "list_dir", {}, false},
        {file_body, "read_file", "nefon/csrc/nemochonk/nemochonk_engine.cu", true},
    };
    const std::string_view extra_tools[] = {"run_command"};

    ChDsgEngine eng;
    const HarvestStats hs = eng.harvest(spans, 2, extra_tools, 1, available_tools);
    CHECK(hs.paths_harvested >= 4);
    CHECK(hs.functions_harvested >= 4);
    CHECK(hs.body_bytes_indexed == file_body.size());

    // Domain isolation: function name is NOT in kDomainPath, path is NOT in kDomainFunctionName!
    CHECK(eng.trie().contains_exact("edit_file", kDomainFunctionName));
    CHECK(eng.trie().contains_exact("run_command", kDomainFunctionName));
    CHECK(!eng.trie().contains_exact("edit_file", kDomainPath));
    CHECK(eng.trie().contains_exact("nefon/csrc/nemochonk/nemochonk_engine.cu", kDomainPath));
    CHECK(eng.trie().contains_exact("nefon/include/settings_registry.hpp", kDomainPath));
    CHECK(!eng.trie().contains_exact("nefon/csrc/nemochonk/nemochonk_engine.cu", kDomainFunctionName));

    // Path Top-K masking on edit_file: rejects typo "nemo/csrc" and premature closing quote!
    const TokenCandidate path_cands[] = {
        {10, "mo/csrc/nemochonk/nemochonk_engine.cu\""},  // typo!
        {11, "fon/csrc/nemochonk/nemochonk_engine.cu\""}, // exact terminal!
        {12, "fon/cs\""},                                 // non-terminal premature close!
        {13, "fon/include/"},                             // valid non-closing prefix!
    };
    MaskResult mr = eng.mask_topk_for_field("path", "edit_file", "ne", path_cands, 4);
    CHECK(mr.should_mask);
    CHECK(!mr.used_full_vocab_fallback);
    CHECK((mr.topk_allowed_bits & (1ULL << 0)) == 0);
    CHECK((mr.topk_allowed_bits & (1ULL << 1)) != 0);
    CHECK((mr.topk_allowed_bits & (1ULL << 2)) == 0);
    CHECK((mr.topk_allowed_bits & (1ULL << 3)) != 0);
    CHECK(mr.allowed_count == 2);

    // Full-vocab fallback when ALL Top-K candidates are invalid!
    const TokenCandidate all_bad[] = {
        {1, "mo/csrc"},
        {2, "w_file"},
        {3, "xt/foo"},
    };
    const std::vector<std::string> full_vocab = {
        "mo/csrc", "w_file", "xt/foo", "fon/", "fon/csrc/", "zzz", "\""
    };
    MaskResult fb = eng.mask_topk_for_field(
        "file_path", "read_file", "ne", all_bad, 3, true,
        full_vocab.data(), full_vocab.size());
    CHECK(fb.should_mask);
    CHECK(fb.used_full_vocab_fallback);
    CHECK(fb.allowed_count == 2);
    CHECK(fb.fallback_allowed_ids.size() == 2);
    CHECK(fb.fallback_allowed_ids[0] == 3 && fb.fallback_allowed_ids[1] == 4);

    // Fail-open #1: brand-new file creation in `write_file` MUST NOT mask!
    MaskResult fo_write = eng.mask_topk_for_field("path", "write_file", "brand_new/", all_bad, 3);
    CHECK(!fo_write.should_mask);

    // Fail-open #2: ungrounded field (`new_string`, `content`, `command`) MUST NOT mask!
    MaskResult fo_ungrounded = eng.mask_topk_for_field("new_string", "edit_file", "ex", all_bad, 3);
    CHECK(!fo_ungrounded.should_mask);

    // Fail-open #3: prefix not in trie (e.g. user manually named an unharvested path) -> fail-open!
    MaskResult fo_unseen = eng.mask_topk_for_field("path", "read_file", "unseen/dir/", all_bad, 3);
    CHECK(!fo_unseen.should_mask);

    // Fail-open #4: empty trie -> fail-open!
    ChDsgEngine empty_eng;
    MaskResult fo_empty = empty_eng.mask_topk_for_field("path", "read_file", "", path_cands, 4);
    CHECK(!fo_empty.should_mask);
}

// ---------------------------------------------------------------------------
// 8. End-to-end streaming JsonToolFieldTracker + ChDsgEngine::mask_topk_active
// ---------------------------------------------------------------------------
void test_streaming_json_tool_field_tracker() {
    ChDsgEngine eng;
    const std::string_view tools[] = {"edit_file", "read_file", "write_file"};
    const ToolOutputSpan spans[] = {
        {"void exl3_moe_kernel() {}", "read_file", "nefon/csrc/nemochonk/nemochonk_engine.cu", true}
    };
    (void)eng.harvest(spans, 1, tools, 3);

    // Outside tool call -> fail-open
    eng.tracker().observe_piece("Let me patch the kernel.\n");
    CHECK(eng.tracker().active_grounding_kind() == FieldGroundingKind::None);

    // Enter [TOOL_CALLS] -> partial function name "edit_"
    eng.tracker().observe_piece("[TOOL_CALLS]edit_");
    CHECK(eng.tracker().active_grounding_kind() == FieldGroundingKind::TrieFunctionName);
    CHECK(!eng.tracker().active_json_string_mode());
    const TokenCandidate fn_cands[] = {
        {1, "fiel[ARGS]"},
        {2, "file[ARGS]"},
        {3, "[ARGS]"},
    };
    MaskResult r_fn = eng.mask_topk_active(fn_cands, 3);
    CHECK(r_fn.should_mask);
    CHECK((r_fn.topk_allowed_bits & (1ULL << 0)) == 0);  // typo "edit_fiel" rejected
    CHECK((r_fn.topk_allowed_bits & (1ULL << 1)) != 0);  // "edit_file[ARGS]" allowed!
    CHECK((r_fn.topk_allowed_bits & (1ULL << 2)) == 0);  // "edit_[ARGS]" non-terminal rejected!

    // Enter JSON args -> "path": "ne
    eng.tracker().observe_piece("file[ARGS]{\"path\": \"ne");
    CHECK(eng.tracker().current_tool() == "edit_file");
    CHECK(eng.tracker().current_key() == "path");
    CHECK(eng.tracker().active_grounding_kind() == FieldGroundingKind::TriePath);
    CHECK(eng.tracker().active_prefix() == "ne");

    // Advance into "old_string": "ex
    eng.tracker().observe_piece("fon/csrc/nemochonk/nemochonk_engine.cu\", \"old_string\": \"ex");
    CHECK(eng.tracker().current_key() == "old_string");
    CHECK(eng.tracker().active_grounding_kind() == FieldGroundingKind::SamSubstring);
    const TokenCandidate old_cands[] = {
        {10, "3_moe_kernel()"},
        {11, "l3_moe_kernel()\""},
    };
    MaskResult r_old = eng.mask_topk_active(old_cands, 2);
    CHECK(r_old.should_mask);
    CHECK((r_old.topk_allowed_bits & (1ULL << 0)) == 0);
    CHECK((r_old.topk_allowed_bits & (1ULL << 1)) != 0);

    // Advance into "new_string": "anything -> MUST fail-open!
    eng.tracker().observe_piece("l3_moe_kernel()\", \"new_string\": \"brand_new_code");
    CHECK(eng.tracker().current_key() == "new_string");
    CHECK(eng.tracker().active_grounding_kind() == FieldGroundingKind::None);
    MaskResult r_new = eng.mask_topk_active(old_cands, 2);
    CHECK(!r_new.should_mask);

    // Close JSON object -> back to Outside
    eng.tracker().observe_piece("\"}");
    CHECK(eng.tracker().state() == JsonToolFieldTracker::State::Outside);
}

// ---------------------------------------------------------------------------
// 9. CPU Microbenchmark: verify < 8 us p99 (LiveTokenSAM) & < 6 us p99 (CH-DSG)
// ---------------------------------------------------------------------------
void test_cpu_microbenchmarks() {
    using Clock = std::chrono::steady_clock;

    // 9a) LiveTokenSAM::query_continuation benchmark (20K-token realistic code/JSON trace)
    LiveTokenSAM tsam(LiveTokenSAM::kDefaultMaxRamBytes);  // 2 MiB cap
    std::vector<int32_t> code_tokens;
    code_tokens.reserve(20000);
    uint64_t rng = 0x55AA55AA11223344ULL;
    // Mix 60% structured recurring C++/JSON phrases + 40% unique identifiers
    std::vector<std::vector<int32_t>> templates(64);
    for (auto& tpl : templates) {
        tpl.resize(16);
        for (int i = 0; i < 16; ++i) tpl[static_cast<size_t>(i)] = static_cast<int32_t>(100 + (next_u64(rng) % 2000));
    }
    while (code_tokens.size() < 20000) {
        const auto& tpl = templates[next_u64(rng) % templates.size()];
        code_tokens.insert(code_tokens.end(), tpl.begin(), tpl.end());
        for (int j = 0; j < 4; ++j) {
            code_tokens.push_back(static_cast<int32_t>(5000 + (next_u64(rng) % 30000)));
        }
    }
    tsam.build(code_tokens);
    CHECK(tsam.memory_bytes() <= tsam.max_ram_bytes());

    constexpr int kIters = 20000;
    std::vector<double> sam_us;
    sam_us.reserve(kIters);
    int32_t out_draft[16] = {};
    int out_ml = 0;
    volatile int64_t sink = 0;

    // Warmup
    for (int i = 0; i < 1000; ++i) {
        const auto& tpl = templates[static_cast<size_t>(i) % templates.size()];
        sink += tsam.query_continuation(tpl.data(), 8, 4, 8, out_draft, &out_ml);
    }

    for (int i = 0; i < kIters; ++i) {
        const auto& tpl = templates[static_cast<size_t>(i) % templates.size()];
        const auto t0 = Clock::now();
        const int dk = tsam.query_continuation(tpl.data(), 8, 4, 8, out_draft, &out_ml);
        const auto t1 = Clock::now();
        sink += dk + out_draft[0];
        sam_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(sam_us.begin(), sam_us.end());
    const double sam_p50 = sam_us[sam_us.size() / 2];
    const double sam_p99 = sam_us[(sam_us.size() * 99) / 100];

    // 9b) ContextByteTrie::mask_topk_candidates (Top-32) benchmark (2,000 harvested paths)
    ContextByteTrie trie(ContextByteTrie::kDefaultMaxRamBytes);
    for (int i = 0; i < 2000; ++i) {
        std::string p = "nefon/csrc/module_" + std::to_string(i / 20) +
                        "/kernel_impl_" + std::to_string(i % 20) + ".cu";
        (void)trie.insert(p, kDomainPath);
    }
    CHECK(trie.memory_bytes() <= ContextByteTrie::kDefaultMaxRamBytes);

    std::vector<std::string> cand_strs;
    std::vector<TokenCandidate> top32(32);
    for (int i = 0; i < 32; ++i) {
        if (i < 4) cand_strs.push_back("module_" + std::to_string(i * 5) + "/");
        else cand_strs.push_back("wrong_dir_" + std::to_string(i) + "/");
    }
    for (int i = 0; i < 32; ++i) top32[static_cast<size_t>(i)] = {1000 + i, cand_strs[static_cast<size_t>(i)]};

    std::vector<double> trie_us;
    trie_us.reserve(kIters);
    for (int i = 0; i < 1000; ++i) {
        sink += trie.mask_topk_candidates("nefon/csrc/", kDomainPath, top32.data(), 32).allowed_count;
    }
    for (int i = 0; i < kIters; ++i) {
        const auto t0 = Clock::now();
        const MaskResult mr = trie.mask_topk_candidates("nefon/csrc/", kDomainPath, top32.data(), 32);
        const auto t1 = Clock::now();
        sink += mr.allowed_count;
        trie_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(trie_us.begin(), trie_us.end());
    const double trie_p50 = trie_us[trie_us.size() / 2];
    const double trie_p99 = trie_us[(trie_us.size() * 99) / 100];

    // 9c) LiveByteSAM::mask_topk_candidates (Top-32) benchmark (~24 KiB file body)
    LiveByteSAM bsam(LiveByteSAM::kDefaultMaxRamBytes);
    std::string body;
    body.reserve(24576);
    for (int i = 0; i < 300; ++i) {
        body += "void exl3_moe_verify_block_" + std::to_string(i) +
                "(const float* x, int M, int K) { stride_acc += M * K; }\n";
    }
    bsam.build(body);
    CHECK(bsam.memory_bytes() <= LiveByteSAM::kDefaultMaxRamBytes);

    std::vector<std::string> sam_cand_strs;
    std::vector<TokenCandidate> sam_top32(32);
    for (int i = 0; i < 32; ++i) {
        if (i < 4) sam_cand_strs.push_back("verify_block_" + std::to_string(i * 10));
        else sam_cand_strs.push_back("typo_block_" + std::to_string(i));
    }
    for (int i = 0; i < 32; ++i) sam_top32[static_cast<size_t>(i)] = {2000 + i, sam_cand_strs[static_cast<size_t>(i)]};

    std::vector<double> bsam_us;
    bsam_us.reserve(kIters);
    for (int i = 0; i < 1000; ++i) {
        sink += bsam.mask_topk_candidates("void exl3_moe_", sam_top32.data(), 32).allowed_count;
    }
    for (int i = 0; i < kIters; ++i) {
        const auto t0 = Clock::now();
        const MaskResult mr = bsam.mask_topk_candidates("void exl3_moe_", sam_top32.data(), 32);
        const auto t1 = Clock::now();
        sink += mr.allowed_count;
        bsam_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(bsam_us.begin(), bsam_us.end());
    const double bsam_p50 = bsam_us[bsam_us.size() / 2];
    const double bsam_p99 = bsam_us[(bsam_us.size() * 99) / 100];

    std::printf(
        "[BENCH] LiveTokenSAM::query_continuation : p50=%.3f us  p99=%.3f us  mem=%zu B (%.1f KiB) states=%zu\n"
        "[BENCH] ContextByteTrie::mask_topk(32)   : p50=%.3f us  p99=%.3f us  mem=%zu B (%.1f KiB) nodes=%zu\n"
        "[BENCH] LiveByteSAM::mask_topk(32)       : p50=%.3f us  p99=%.3f us  mem=%zu B (%.1f KiB) states=%zu\n",
        sam_p50, sam_p99, tsam.memory_bytes(), static_cast<double>(tsam.memory_bytes()) / 1024.0, tsam.state_count(),
        trie_p50, trie_p99, trie.memory_bytes(), static_cast<double>(trie.memory_bytes()) / 1024.0, trie.node_count(),
        bsam_p50, bsam_p99, bsam.memory_bytes(), static_cast<double>(bsam.memory_bytes()) / 1024.0, bsam.state_count());
    (void)sink;

    // Under ASan/UBSan skip strict wall-clock thresholds; enforce them on optimized non-sanitizer builds.
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_UNDEFINED__)
    CHECK(sam_p99 < 8.0);
    CHECK(trie_p99 < 6.0);
    CHECK(bsam_p99 < 6.0);
#endif
}

}  // namespace

int main() {
    RUN_TEST(test_env_toggles_default_off);
    RUN_TEST(test_live_byte_sam_code_exactness);
    RUN_TEST(test_live_byte_sam_old_string_grounding);
    RUN_TEST(test_live_byte_sam_memory_cap);
    RUN_TEST(test_live_token_sam_specdec_exactness);
    RUN_TEST(test_live_token_sam_sync_and_cap);
    RUN_TEST(test_context_byte_trie_grounding_and_failopen);
    RUN_TEST(test_streaming_json_tool_field_tracker);
    RUN_TEST(test_cpu_microbenchmarks);

    std::printf("\nSummary: %d/%d tests passed.\n", g_tests_run - g_tests_failed, g_tests_run);
    return (g_tests_failed == 0) ? 0 : 1;
}
