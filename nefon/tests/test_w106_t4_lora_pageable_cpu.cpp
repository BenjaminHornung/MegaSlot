// ============================================================================
// Wave-106 Track 4: Standalone C++20 Unit Tests (0% GPU, ASan+UBSan, -Werror)
//
// Covers:
//   1. settings_registry.hpp uniqueness + safe defaults for NEFON_LORA_SPLIT_TRAILING_INST_CLOSE
//      and all 4 unlocked pageable-8M parent flags (all default "0") + NEFON_DSA_MQA_VRAM_STAGE
//   2. Bug Fix A: RuntimeLoRAState::is_effective_for_batch() + mqa_vram_stage_eligible_policy()
//      across :answer / :think / :all cassettes, ph=0/1/2, slot0/slot1, in_v4_micro_m2, pageable_8m
//   3. Bug Fix B: lora_phase_split::plan_trailing_inst_close_split() exactness across single-turn
//      effort=none, effort=high, multi-turn, literal [/THINK], short prompts, missing markers,
//      degenerate tokenizers, prefix-cache boundaries, and 10,000 randomized fuzz sequences
//   4. Pageable-8M unlock: dd3::plan_wo_hoist() GDP allowed vs DSA blocked in pageable mode,
//      plus safety guards intact
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -Inefon/include
//       nefon/tests/test_w106_t4_lora_pageable_cpu.cpp -o /tmp/test_w106_t4
// ============================================================================

#include "nemochonk_dd3_hoist_plan.hpp"
#include "nemochonk_generation_policy.hpp"
#include "nemochonk_lora_phase_split.hpp"
#include "settings_registry.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) noexcept {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

constexpr int64_t kBos = 1;
constexpr int64_t kEos = 2;
constexpr int64_t kInstOpen = 3;
constexpr int64_t kInstClose = 4;
constexpr int64_t kThinkOpen = 100;
constexpr int64_t kThinkClose = 101;
constexpr int64_t kWord = 500;
constexpr size_t kMiB = 1ULL << 20;

// Mirrors stage_runtime_lora_think_flags() exactly.
struct ScanResult {
    std::vector<uint8_t> phases;
    uint8_t end_phase = 0u;
    uint8_t batch_mask = 0u;
    bool batch_active = false;
};

ScanResult scan_chunk(
    const std::vector<int64_t>& toks,
    int start,
    int len,
    int64_t peek_next_tok,
    uint8_t init_ph,
    bool has_chat_markers,
    bool lora_expect_think,
    uint8_t gate_mask,
    int active_idx)
{
    ScanResult res;
    res.phases.reserve(static_cast<size_t>(len));
    uint8_t ph = init_ph;
    for (int m = 0; m < len; ++m) {
        const int64_t tid = toks[static_cast<size_t>(start + m)];
        const int64_t next_t = (m + 1 < len) ? toks[static_cast<size_t>(start + m + 1)] : peek_next_tok;
        ph = hf::nemochonk::lora_phase_split::step_phase(
            ph, tid, next_t,
            has_chat_markers, lora_expect_think,
            has_chat_markers ? kInstOpen : -1,
            has_chat_markers ? kInstClose : -1,
            kThinkOpen, kThinkClose, kEos);
        res.phases.push_back(ph);
        res.batch_mask |= static_cast<uint8_t>(1u << (ph <= 2u ? ph : 2u));
    }
    res.end_phase = ph;
    res.batch_active = (active_idx != 0) && ((res.batch_mask & gate_mask) != 0u);
    return res;
}

hf::nemochonk::lora_phase_split::Input make_split_input(
    const std::vector<int64_t>& toks,
    int64_t peek_next = -1,
    uint8_t gate_mask = static_cast<uint8_t>(1u << 2),
    bool expect_think = false,
    uint8_t init_ph = 0u)
{
    hf::nemochonk::lora_phase_split::Input in{};
    in.enabled = true;
    in.has_runtime_lora = true;
    in.active_runtime_lora_idx = 1;
    in.has_slot0_eff = false;
    in.has_slot1_eff = false;
    in.gate_mask = gate_mask;
    in.lora_expect_think = expect_think;
    in.initial_phase_state = init_ph;
    in.inst_open_id = kInstOpen;
    in.inst_close_id = kInstClose;
    in.think_open_id = kThinkOpen;
    in.think_close_id = kThinkClose;
    in.phase_eos_id = kEos;
    in.row_think_cap = 8192;
    in.tokens = toks.data();
    in.m = static_cast<int>(toks.size());
    in.peek_next_tok = peek_next;
    in.align = 16;
    in.min_prefix_rows = 256;
    return in;
}

hf::nemochonk::dd3::WoHoistInput make_wo_base(bool is_gdp, int m_wide = 8192) {
    hf::nemochonk::dd3::WoHoistInput in{};
    in.enabled = true;
    in.rd_group = (m_wide == 8192) ? 4 : 2;
    in.m_wide = m_wide;
    in.s = 2048;
    in.h = 3072;
    in.num_experts = 512;
    in.wo_in_dim = is_gdp ? 1536 : 3072;
    in.is_gdp = is_gdp;
    in.has_shared_big = true;
    in.shared_big_bytes = (m_wide == 8192) ? (176ULL * kMiB) : (144ULL * kMiB);
    in.scratch_bytes = 96ULL * kMiB;
    in.gdp_qkv_bytes = is_gdp
        ? (2048ULL * (24ULL * 128ULL + 24ULL * 3ULL * 128ULL + 24ULL * 3ULL * 64ULL) * 4ULL)
        : 0ULL;
    in.buf_qkv_aliases_shared = is_gdp;
    in.stream_index_enabled = !is_gdp;
    in.shared_base = 0x100000000ULL;
    in.dsa_attn_out_addr = is_gdp ? 0ULL : (in.shared_base + 16ULL * kMiB);
    in.idx_scores_addr = is_gdp ? 0ULL : (in.shared_base + 48ULL * kMiB);
    in.has_wo_lora_wide = false;
    in.audit_enabled = false;
    in.kv_prefetch_active = false;
    in.pageable_8m_active = false;
    in.cpu_mqa_active = false;
    in.dsa_idx_cpu_avx512 = false;
    in.dsa_stride_kv = 0;
    in.wo_is_exl3 = true;
    in.wo_has_suh_svh = true;
    in.wo_in_features = in.wo_in_dim;
    in.wo_out_features = in.h;
    return in;
}

// ---------------------------------------------------------------------------
// Suite 1: settings_registry.hpp uniqueness & safe defaults
// ---------------------------------------------------------------------------
void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    CHECK(!reg.empty());
    std::unordered_set<std::string> seen;
    int dupes = 0;
    auto find_spec = [&](const std::string& target) -> const hf::settings::Spec* {
        for (const auto& sp : reg) {
            if (target == sp.name) return &sp;
        }
        return nullptr;
    };
    for (const auto& sp : reg) {
        if (!seen.insert(std::string(sp.name)).second) {
            ++dupes;
            std::fprintf(stderr, "[FAIL] duplicate key: %s\n", sp.name);
        }
    }
    CHECK(dupes == 0);

    const auto check_bool_default = [&](const char* key, const char* expected) {
        const auto* sp = find_spec(key);
        CHECK(sp != nullptr);
        if (sp) {
            CHECK(sp->type == hf::settings::Type::Bool);
            CHECK(std::string(sp->default_value) == expected);
        }
    };
    check_bool_default("NEFON_LORA_SPLIT_TRAILING_INST_CLOSE", "0");
    check_bool_default("NEFON_GDP_4OUT_BF16", "0");
    check_bool_default("NEFON_SHEXP_PARALLEL_STREAM", "0");
    check_bool_default("NEFON_DSA_MOE_STEP24_GRAPHS", "0");
    check_bool_default("NEFON_SB_HOIST_WO", "0");
    check_bool_default("NEFON_DSA_MQA_VRAM_STAGE", "1");
}

// ---------------------------------------------------------------------------
// Suite 2: Bug Fix A — MQA VRAM stage eligibility with :answer vs :all
// ---------------------------------------------------------------------------
void test_mqa_vram_stage_lora() {
    using hf::nemochonk::RuntimeLoRAState;
    using hf::nemochonk::mqa_vram_stage_eligible_policy;

    const auto eval_stage = [&](const RuntimeLoRAState& st, bool lora_batch_active,
                                bool in_v4_m2 = false, bool pageable_8m = true,
                                bool kv_native = true, int env_val = 1) {
        const bool eff = st.is_effective_for_batch(lora_batch_active, in_v4_m2);
        return mqa_vram_stage_eligible_policy(
            env_val, /*kv_is_host=*/true, pageable_8m, /*m_rows=*/2048, /*sparse=*/true,
            /*have_stage=*/true, /*prefetch_active=*/false, /*capturing=*/false,
            /*visible_end_rows=*/65536, /*row_bytes=*/256, /*stage_cap_bytes=*/96ULL * kMiB,
            kv_native, eff);
    };

    const RuntimeLoRAState no_lora{false, 0, false, false};
    const RuntimeLoRAState loaded_inactive{true, 0, false, false};
    const RuntimeLoRAState slot2_selected{true, 1, false, false};
    const RuntimeLoRAState slot0_active{false, 0, true, false};
    const RuntimeLoRAState slot1_active{false, 0, false, true};

    // Pure baseline: no LoRA -> allowed.
    CHECK(eval_stage(no_lora, false));
    CHECK(eval_stage(loaded_inactive, false));
    // Mirrors EH:3313 verbatim: if caller sets lora_batch_active=true while loaded=true,
    // is_effective_for_batch returns true (in engine, stage_runtime_lora_think_flags keeps
    // lora_batch_active_=false whenever active_runtime_lora_idx_==0).
    CHECK(loaded_inactive.is_effective_for_batch(true));
    CHECK(!eval_stage(loaded_inactive, true));
    CHECK(slot2_selected.is_effective_for_batch(true));
    CHECK(!loaded_inactive.is_effective_for_batch(false));

    // :answer cassette on pure ph=0u / ph=1u prompts: lora_batch_active==false!
    // Old guard (!has_effective_runtime_lora()) wrongly blocked this!
    CHECK(slot2_selected.has_effective_runtime_lora());
    CHECK(!slot2_selected.is_effective_for_batch(false));
    CHECK(eval_stage(slot2_selected, /*lora_batch_active=*/false));

    // :answer cassette on ph=2u chunk, or :all cassette on ph=0/1/2: lora_batch_active==true -> blocked.
    for (uint8_t ph : {uint8_t(0), uint8_t(1), uint8_t(2)}) {
        const uint8_t bit = static_cast<uint8_t>(1u << ph);
        const bool ans_active = (bit & static_cast<uint8_t>(1u << 2)) != 0u;
        const bool think_active = (bit & static_cast<uint8_t>(1u << 1)) != 0u;
        const bool all_active = (bit & static_cast<uint8_t>(0x7u)) != 0u;
        CHECK(eval_stage(slot2_selected, ans_active) == (ph != 2u));
        CHECK(eval_stage(slot2_selected, think_active) == (ph != 1u));
        CHECK(!eval_stage(slot2_selected, all_active));
    }

    // slot0 (alpha > 0) or slot1 forces runtime_lora_effective_active()==true -> always blocked.
    CHECK(!eval_stage(slot0_active, false));
    CHECK(!eval_stage(slot1_active, false));

    // V4 m=2 micro pass disables runtime LoRA -> allowed (assuming other gates pass).
    CHECK(slot0_active.is_effective_for_batch(true, /*in_v4_micro_m2=*/true) == false);
    CHECK(eval_stage(slot0_active, true, /*in_v4_micro_m2=*/true));

    // Non-LoRA guards remain intact.
    CHECK(!eval_stage(slot2_selected, false, false, /*pageable_8m=*/true, /*kv_native=*/false));
    CHECK(eval_stage(slot2_selected, false, false, /*pageable_8m=*/false, /*kv_native=*/false));
    CHECK(!eval_stage(slot2_selected, false, false, true, true, /*env_val=*/0));
    CHECK(eval_stage(slot2_selected, false, false, true, true, /*env_val=*/-1));
    CHECK(!mqa_vram_stage_eligible_policy(
        1, true, false, 2048, true, true, false, false, 65536, 0, 96ULL * kMiB, false, false));
    CHECK(!mqa_vram_stage_eligible_policy(
        1, true, false, 2048, true, true, false, false, 0, 256, 96ULL * kMiB, false, false));
    CHECK(!mqa_vram_stage_eligible_policy(
        1, true, false, 2048, true, true, false, false, 500000, 256, 96ULL * kMiB, false, false));
    // Default 12-arg backwards compatibility (runtime_lora_active defaults to false).
    CHECK(mqa_vram_stage_eligible_policy(
        1, true, false, 2048, true, true, false, false, 65536, 256, 96ULL * kMiB, false));
}

// ---------------------------------------------------------------------------
// Suite 3: Bug Fix B — Trailing [/INST] chunk-boundary preservation
// ---------------------------------------------------------------------------
void verify_split_equivalence(
    const std::vector<int64_t>& toks,
    int64_t peek_next,
    uint8_t init_ph,
    bool expect_think,
    uint8_t gate_mask,
    bool expect_split,
    int expected_split_m = -1)
{
    namespace lps = hf::nemochonk::lora_phase_split;
    const auto in = make_split_input(toks, peek_next, gate_mask, expect_think, init_ph);
    const lps::Plan p = lps::plan_trailing_inst_close_split(in);
    CHECK(p.did_split == expect_split);
    if (expect_split && expected_split_m >= 0) {
        CHECK(p.split_m == expected_split_m);
    }

    const int n = static_cast<int>(toks.size());
    const ScanResult unsplit = scan_chunk(
        toks, 0, n, peek_next, init_ph, /*has_chat_markers=*/true, expect_think, gate_mask, 1);

    if (p.did_split) {
        CHECK(p.split_m >= in.min_prefix_rows && p.split_m < n);
        CHECK((p.split_m % in.align) == 0);

        const int64_t mid_peek = toks[static_cast<size_t>(p.split_m)];
        const ScanResult s0 = scan_chunk(
            toks, 0, p.split_m, mid_peek, init_ph, true, expect_think, gate_mask, 1);
        const ScanResult s1 = scan_chunk(
            toks, p.split_m, n - p.split_m, peek_next, s0.end_phase, true, expect_think, gate_mask, 1);

        // Prefix chunk must have ZERO LoRA activation on :answer!
        CHECK(!s0.batch_active);
        CHECK((s0.batch_mask & static_cast<uint8_t>(1u << 2)) == 0u);
        // Tail chunk carries the trailing [/INST] ph=2u.
        CHECK(s1.batch_active);
        // Exact per-token phase vector & end state must match unsplit execution 100%.
        CHECK(s0.phases.size() + s1.phases.size() == unsplit.phases.size());
        CHECK(s1.end_phase == unsplit.end_phase);
        bool all_match = true;
        for (int i = 0; i < p.split_m; ++i) {
            if (s0.phases[static_cast<size_t>(i)] != unsplit.phases[static_cast<size_t>(i)]) {
                all_match = false;
                break;
            }
        }
        for (int i = p.split_m; i < n && all_match; ++i) {
            if (s1.phases[static_cast<size_t>(i - p.split_m)] != unsplit.phases[static_cast<size_t>(i)]) {
                all_match = false;
                break;
            }
        }
        CHECK(all_match);
    }
}

void test_trailing_inst_close_split() {
    namespace lps = hf::nemochonk::lora_phase_split;
    auto make_prompt = [](int len) {
        std::vector<int64_t> t(static_cast<size_t>(len), kWord);
        if (len >= 2) { t[0] = kBos; t[1] = kInstOpen; }
        if (len >= 3) { t[static_cast<size_t>(len - 1)] = kInstClose; }
        return t;
    };

    // Single-turn effort=none: 4096 -> 4080 + 16, 8192 -> 8176 + 16, 2048 -> 2032 + 16, 904 -> 896 + 8, 257 -> 256 + 1.
    verify_split_equivalence(make_prompt(4096), -1, 0u, false, 0x4u, true, 4080);
    verify_split_equivalence(make_prompt(8192), -1, 0u, false, 0x4u, true, 8176);
    verify_split_equivalence(make_prompt(2048), -1, 0u, false, 0x4u, true, 2032);
    verify_split_equivalence(make_prompt(904), -1, 0u, false, 0x4u, true, 896);
    verify_split_equivalence(make_prompt(257), -1, 0u, false, 0x4u, true, 256);

    // Effort=high (lora_expect_think=true) -> never splits.
    verify_split_equivalence(make_prompt(4096), -1, 0u, true, 0x4u, false);

    // Next token after chunk is [THINK] -> [/INST] is ph=0u -> never splits.
    verify_split_equivalence(make_prompt(4096), kThinkOpen, 0u, false, 0x4u, false);

    // Non-:answer gates (:think=0x2, :all=0x7) -> never splits.
    verify_split_equivalence(make_prompt(4096), -1, 0u, false, 0x2u, false);
    verify_split_equivalence(make_prompt(4096), -1, 0u, false, 0x7u, false);

    // Multi-turn chat with historical answer (effort=none AND effort=high patterns) -> never splits.
    {
        auto mt = make_prompt(4096);
        mt[100] = kInstClose;
        mt[101] = kWord;  // historical answer without [THINK] -> ph=2u at row 100
        mt[200] = kEos;
        mt[201] = kInstOpen;
        verify_split_equivalence(mt, -1, 0u, false, 0x4u, false);
    }
    {
        auto mt = make_prompt(4096);
        mt[100] = kInstClose;
        mt[101] = kThinkOpen;
        mt[150] = kThinkClose;  // historical answer after [/THINK] -> ph=2u at row 150
        mt[200] = kEos;
        mt[201] = kInstOpen;
        verify_split_equivalence(mt, -1, 0u, false, 0x4u, false);
    }
    // Composition with Track 11: [TOOL_CALLS] resets ph=2u -> 0u before trailing [/INST].
    {
        constexpr int64_t kToolCalls = 9;
        std::vector<int64_t> tc(4096, kWord);
        tc[0] = kToolCalls;
        tc[4095] = kInstClose;
        auto in = make_split_input(tc, -1, 0x4u, false, /*init_ph=*/2u);
        in.tool_calls_id = kToolCalls;
        in.lora_answer_skip_tool_calls = true;
        const lps::Plan p_skip = lps::plan_trailing_inst_close_split(in);
        CHECK(p_skip.did_split);
        CHECK(p_skip.split_m == 4080);

        in.lora_answer_skip_tool_calls = false;
        const lps::Plan p_legacy = lps::plan_trailing_inst_close_split(in);
        CHECK(!p_legacy.did_split);

        CHECK(lps::step_phase(2u, kToolCalls, kWord, true, false,
                              kInstOpen, kInstClose, kThinkOpen, kThinkClose, kEos,
                              kToolCalls, true) == 0u);
        CHECK(lps::step_phase(2u, kToolCalls, kWord, true, false,
                              kInstOpen, kInstClose, kThinkOpen, kThinkClose, kEos,
                              kToolCalls, false) == 2u);
    }
    // Earlier [INST]...[/INST][THINK] followed by new [INST]...[/INST] with NO [/THINK] -> splits cleanly!
    {
        auto t = make_prompt(4096);
        t[100] = kInstClose;
        t[101] = kThinkOpen;
        t[200] = kInstOpen;
        verify_split_equivalence(t, -1, 0u, false, 0x4u, true, 4080);
    }
    // Literal [/THINK] inside prompt text -> ph=2u in prefix -> never splits.
    {
        auto t = make_prompt(4096);
        t[500] = kThinkClose;
        verify_split_equivalence(t, -1, 0u, false, 0x4u, false);
    }
    // Short prompts (1, 16, 255, 256) -> never splits.
    verify_split_equivalence(make_prompt(1), -1, 0u, false, 0x4u, false);
    verify_split_equivalence(make_prompt(16), -1, 0u, false, 0x4u, false);
    verify_split_equivalence(make_prompt(255), -1, 0u, false, 0x4u, false);
    verify_split_equivalence(make_prompt(256), -1, 0u, false, 0x4u, false);

    // Multi-chunk 8192-tok prompt ending in [/INST]: chunk 0 (0..4095) clean, chunk 1 (4096..8191) splits 4080 + 16.
    {
        std::vector<int64_t> full(8192, kWord);
        full[0] = kBos; full[1] = kInstOpen; full[8191] = kInstClose;
        const ScanResult ref = scan_chunk(full, 0, 8192, -1, 0u, true, false, 0x4u, 1);
        const ScanResult c0 = scan_chunk(full, 0, 4096, full[4096], 0u, true, false, 0x4u, 1);
        CHECK(!c0.batch_active && c0.end_phase == 0u);
        std::vector<int64_t> c1_toks(full.begin() + 4096, full.end());
        const auto p1 = lps::plan_trailing_inst_close_split(make_split_input(c1_toks, -1, 0x4u, false, c0.end_phase));
        CHECK(p1.did_split && p1.split_m == 4080);
        const ScanResult c1a = scan_chunk(full, 4096, 4080, full[8176], c0.end_phase, true, false, 0x4u, 1);
        const ScanResult c1b = scan_chunk(full, 8176, 16, -1, c1a.end_phase, true, false, 0x4u, 1);
        CHECK(!c1a.batch_active && c1b.batch_active && c1b.end_phase == ref.end_phase);
        CHECK(c1b.end_phase == 2u);
        // Simulate prefix-cache boundary at 256-aligned pos 4096 and 8192:
        // split leaves 256-aligned boundary 4096 untouched and tail chunk reaches 8192.
        CHECK((4096 % 256) == 0);
        CHECK(((4096 + 4080) % 256) != 0);
        CHECK(((4096 + 4080 + 16) % 256) == 0);
        // Next iteration on tail (16 rows) does not re-split (termination).
        std::vector<int64_t> tail(full.begin() + 8176, full.end());
        CHECK(!lps::plan_trailing_inst_close_split(make_split_input(tail, -1, 0x4u, false, c1a.end_phase)).did_split);
    }

    // Fail-closed preconditions.
    {
        auto t = make_prompt(4096);
        auto in = make_split_input(t);
        in.enabled = false;               CHECK(!lps::plan_trailing_inst_close_split(in).did_split);
        in = make_split_input(t); in.has_runtime_lora = false;      CHECK(!lps::plan_trailing_inst_close_split(in).did_split);
        in = make_split_input(t); in.active_runtime_lora_idx = 0;   CHECK(!lps::plan_trailing_inst_close_split(in).did_split);
        in = make_split_input(t); in.has_slot0_eff = true;          CHECK(!lps::plan_trailing_inst_close_split(in).did_split);
        in = make_split_input(t); in.has_slot1_eff = true;          CHECK(!lps::plan_trailing_inst_close_split(in).did_split);
        in = make_split_input(t); in.inst_open_id = -1;             CHECK(!lps::plan_trailing_inst_close_split(in).did_split);
        in = make_split_input(t); in.inst_close_id = -1;            CHECK(!lps::plan_trailing_inst_close_split(in).did_split);
        in = make_split_input(t); in.row_think_cap = 2048;          CHECK(!lps::plan_trailing_inst_close_split(in).did_split);
        in = make_split_input(t); in.align = 0;                     CHECK(!lps::plan_trailing_inst_close_split(in).did_split);
        in = make_split_input(t); in.think_open_id = kInstClose;    CHECK(!lps::plan_trailing_inst_close_split(in).did_split);
        in = make_split_input(t); in.initial_phase_state = 2u;      CHECK(!lps::plan_trailing_inst_close_split(in).did_split);
        // If initial_phase_state==2u but token 0 is [INST], token 0 transitions to 0u -> still exact!
        auto t2 = t; t2[0] = kInstOpen;
        verify_split_equivalence(t2, -1, 2u, false, 0x4u, true, 4080);
    }

    // Randomized fuzz test: 10,000 random sequences verifying 100% exact per-token ph & end_phase.
    std::mt19937 rng(0x1064CAFEu);
    const int64_t vocab[] = {kWord, kWord + 1, kInstOpen, kInstClose, kThinkOpen, kThinkClose, kEos};
    std::uniform_int_distribution<int> len_dist(1, 1025);
    std::uniform_int_distribution<int> tok_dist(0, 6);
    std::uniform_int_distribution<int> ph_dist(0, 2);
    std::uniform_int_distribution<int> peek_dist(-1, 6);
    std::uniform_int_distribution<int> force_end(0, 1);
    int split_hits = 0;
    for (int iter = 0; iter < 10000; ++iter) {
        const int len = len_dist(rng);
        std::vector<int64_t> t(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) {
            t[static_cast<size_t>(i)] = vocab[tok_dist(rng)];
        }
        if (force_end(rng) == 1 && len >= 257) {
            // Bias half of long cases toward clean prompts ending in [/INST].
            for (int i = 0; i < len - 1; ++i) {
                const int64_t x = t[static_cast<size_t>(i)];
                if (x == kInstClose || x == kThinkClose) t[static_cast<size_t>(i)] = kWord;
            }
            t[0] = kInstOpen;
            t[static_cast<size_t>(len - 1)] = kInstClose;
        }
        const uint8_t init_ph = static_cast<uint8_t>(ph_dist(rng));
        const int pk = peek_dist(rng);
        const int64_t peek = (pk < 0) ? -1 : vocab[pk];
        const auto in = make_split_input(t, peek, 0x4u, false, init_ph);
        const auto p = lps::plan_trailing_inst_close_split(in);
        if (!p.did_split) {
            CHECK(p.split_m == len);
            continue;
        }
        ++split_hits;
        const ScanResult ref = scan_chunk(t, 0, len, peek, init_ph, true, false, 0x4u, 1);
        const ScanResult s0 = scan_chunk(t, 0, p.split_m, t[static_cast<size_t>(p.split_m)], init_ph, true, false, 0x4u, 1);
        const ScanResult s1 = scan_chunk(t, p.split_m, len - p.split_m, peek, s0.end_phase, true, false, 0x4u, 1);
        if (s0.batch_active || !s1.batch_active || s1.end_phase != ref.end_phase || (p.split_m % 16) != 0) {
            CHECK(false);
            break;
        }
        for (int i = 0; i < len; ++i) {
            const uint8_t got = (i < p.split_m)
                ? s0.phases[static_cast<size_t>(i)]
                : s1.phases[static_cast<size_t>(i - p.split_m)];
            if (got != ref.phases[static_cast<size_t>(i)]) {
                CHECK(false);
                break;
            }
        }
    }
    CHECK(split_hits > 1000);
}

// ---------------------------------------------------------------------------
// Suite 4: Pageable-8M unlock in dd3::plan_wo_hoist() (GDP allowed, DSA blocked)
// ---------------------------------------------------------------------------
void test_plan_wo_hoist_pageable() {
    using hf::nemochonk::dd3::plan_wo_hoist;

    // Non-pageable baseline: both GDP (8192) and DSA (8192, 4096) eligible.
    CHECK(plan_wo_hoist(make_wo_base(true, 8192)).eligible);
    CHECK(plan_wo_hoist(make_wo_base(false, 8192)).eligible);
    CHECK(plan_wo_hoist(make_wo_base(false, 4096)).eligible);

    // Pageable-8M active: GDP unlocked, DSA MUST stay gated!
    {
        auto in = make_wo_base(true, 8192);
        in.pageable_8m_active = true;
        CHECK(plan_wo_hoist(in).eligible);
    }
    {
        auto in = make_wo_base(false, 8192);
        in.pageable_8m_active = true;
        CHECK(!plan_wo_hoist(in).eligible);
    }
    {
        auto in = make_wo_base(false, 4096);
        in.pageable_8m_active = true;
        CHECK(!plan_wo_hoist(in).eligible);
    }

    // GDP safety checks remain enforced in pageable mode.
    {
        auto in = make_wo_base(true, 8192);
        in.pageable_8m_active = true;
        in.buf_qkv_aliases_shared = false;
        CHECK(!plan_wo_hoist(in).eligible);
    }
    {
        auto in = make_wo_base(true, 8192);
        in.pageable_8m_active = true;
        in.gdp_qkv_bytes = 153ULL * kMiB;
        CHECK(!plan_wo_hoist(in).eligible);
    }
    {
        auto in = make_wo_base(true, 8192);
        in.pageable_8m_active = true;
        in.has_wo_lora_wide = true;
        CHECK(!plan_wo_hoist(in).eligible);
    }
    {
        auto in = make_wo_base(true, 8192);
        in.pageable_8m_active = true;
        in.kv_prefetch_active = true;
        CHECK(!plan_wo_hoist(in).eligible);
    }
}

} // namespace

int main() {
    test_settings_registry();
    test_mqa_vram_stage_lora();
    test_trailing_inst_close_split();
    test_plan_wo_hoist_pageable();
    std::printf("[w106_t4] pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
