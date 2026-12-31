// Wave-108 D CPU-only ASan+UBSan -Werror test (0% GPU):
//   1. settings_registry.hpp uniqueness & NEFON_BP1S_REAL_EXEC Bool default "0".
//   2. Loads REAL /home/hornung/AI/scratch/w106_prefill/bp3_tekken_v15_safety_lut.bin (294,912 B).
//   3. Gate & bounds checks: disabled/no-rollback/[THINK]/L_skip<4/max_verify_m_cap() in {4,8,16,32}.
//   4. BP-3 adversarial vetoes on real Tekken-v15 token IDs (ID 55109 '<b', 'ad'+'mit',
//      branch anchor 'if', sensitive '"path"', uncopied ident Over-Copy trap).
//   5. Exact mid-span rollback: j=3 of 10 skipped tokens (+3 trailing unc, M=14<=16) commits
//      0..2 + exact target token at 3, drops 4..12, KV cursor == base_pos + 4.
//   6. 5,000 synthetic JSON / Code / Copy / Mismatch steps (greedy T=0 + coupled DICE T>0)
//      proving TVD=0.000000 (0 oracle mismatches) and 3.0-4.0x round reduction vs K=3 baseline.

#include "nefon_bp3_tekken_guard.hpp"
#include "nemochonk_bp1s_deferred_audit.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr const char* kRealBp3LutPath =
    "/home/hornung/AI/scratch/w106_prefill/bp3_tekken_v15_safety_lut.bin";

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

uint64_t xorshift64(uint64_t& s) noexcept {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

struct TokSample {
    int32_t id;
    std::string_view bytes;
    bool copied;
};

// Real Tekken-v15 token IDs verified directly against bp3_tekken_v15_safety_lut.bin.
constexpr std::array<TokSample, 16> kJsonSafeTokens = {{
    {1123, "{", false},
    {1010, "\n", false},
    {1257, "    ", false},
    {1034, "\"", false},
    {1557, "\":", false},
    {1032, " ", false},
    {1091, "[", false},
    {1093, "]", false},
    {1588, "\",", false},
    {1480, ",\n", false},
    {1418, " \"", false},
    {1426, " {", false},
    {1450, " }", false},
    {1125, "}", false},
    {1869, "}\n", false},
    {21843, "{}", false},
}};

constexpr std::array<TokSample, 16> kCodeCopySafeTokens = {{
    {2227, " const", false},
    {1736, " res", true},
    {1032, " ", false},
    {2038, " val", true},
    {1044, ",", false},
    {2512, " data", true},
    {1058, ":", false},
    {2870, " void", false},
    {17507, " ctx", true},
    {1032, " ", false},
    {26116, " buf", true},
    {1044, ",", false},
    {4173, " key", true},
    {2375, " out", true},
    {3161, ");", false},
    {1010, "\n", false},
}};

struct ToyKvEngine {
    std::vector<int32_t> kv_tokens;
    int pos = 0;

    void reset(int init_pos) {
        kv_tokens.assign(static_cast<size_t>(init_pos), -1);
        pos = init_pos;
    }

    // Simulates forward_verify(pending, draft[0..K)) against an exact target oracle sequence
    // `oracle[0..K]` (where oracle[r] is the exact 95B token at step r).
    // Performs exact rollback so kv_tokens contains ONLY pending + accepted[0..n_acc).
    std::pair<int, int32_t> verify_greedy(
        int32_t pending,
        std::span<const int32_t> drafts,
        std::span<const int32_t> oracle_next) {
        const int K = static_cast<int>(drafts.size());
        require(static_cast<int>(oracle_next.size()) >= K + 1, "oracle size");
        // Speculatively append pending + all drafts
        kv_tokens.push_back(pending);
        for (int i = 0; i < K; ++i) kv_tokens.push_back(drafts[static_cast<size_t>(i)]);
        pos += 1 + K;

        int n_acc = 0;
        while (n_acc < K && drafts[static_cast<size_t>(n_acc)] == oracle_next[static_cast<size_t>(n_acc)]) {
            ++n_acc;
        }
        const int32_t next_tok = oracle_next[static_cast<size_t>(n_acc)];
        // Exact DeltaLog-GDP3 / KV rollback to base_pos + 1 + n_acc
        const int target_len = pos - (K - n_acc);
        kv_tokens.resize(static_cast<size_t>(target_len));
        pos = target_len;
        return {n_acc, next_tok};
    }
};

void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    bool found_real_exec = false;
    bool found_deferred = false;
    bool found_min_skip = false;
    for (const auto& s : reg) {
        require(seen.insert(s.name).second, "duplicate settings_registry key");
        if (std::string_view(s.name) == "NEFON_BP1S_REAL_EXEC") {
            found_real_exec = true;
            require(s.type == hf::settings::Type::Bool, "NEFON_BP1S_REAL_EXEC must be Bool");
            require(std::string_view(s.default_value) == "0", "NEFON_BP1S_REAL_EXEC default must be 0");
        } else if (std::string_view(s.name) == "NEFON_BP1S_DEFERRED_AUDIT") {
            found_deferred = true;
            require(s.type == hf::settings::Type::Bool, "NEFON_BP1S_DEFERRED_AUDIT must be Bool");
            require(std::string_view(s.default_value) == "0", "NEFON_BP1S_DEFERRED_AUDIT default must be 0");
        } else if (std::string_view(s.name) == "NEFON_BP1S_MIN_SKIP") {
            found_min_skip = true;
            require(s.type == hf::settings::Type::Int, "NEFON_BP1S_MIN_SKIP must be Int");
            require(std::string_view(s.default_value) == "4", "NEFON_BP1S_MIN_SKIP default must be 4");
        }
    }
    require(found_real_exec && found_deferred && found_min_skip, "all BP-1S flags registered");
    std::cout << "[PASS] settings_registry uniqueness (" << reg.size()
              << " keys, NEFON_BP1S_REAL_EXEC Bool default=0)\n";
}

void test_gates_bounds_and_vetoes(const std::array<uint16_t, nefon::bp3::kVocabSize>& lut) {
    using namespace hf::nemochonk::bp1s;
    nefon::bp3::TekkenGuard guard(std::span<const uint16_t>{lut});
    require(guard.status() == nefon::bp3::LutStatus::Ok, "real BP-3 LUT status Ok");

    std::array<int32_t, 15> ids{};
    std::array<std::string_view, 15> bytes{};
    std::array<bool, 15> copied{};
    for (size_t i = 0; i < 15; ++i) {
        ids[i] = kJsonSafeTokens[i % kJsonSafeTokens.size()].id;
        bytes[i] = kJsonSafeTokens[i % kJsonSafeTokens.size()].bytes;
        copied[i] = kJsonSafeTokens[i % kJsonSafeTokens.size()].copied;
    }

    Bp1sRealExecBounds b16{};
    b16.verify_capacity = 15;
    b16.verify_buf_rows = 17;
    b16.max_chunk_k = 16;
    b16.headroom_k = 64;
    b16.min_skip = 4;
    b16.max_skip_cap = 12;
    b16.max_m_unc = 4;
    b16.deltalog_or_rollback_ok = true;
    require(b16.max_verify_m_cap() == 16 && b16.max_draft_k_cap() == 15, "b16 cap exact");

    // Disabled when enabled=0 even if real_exec=1
    {
        Bp1sDeferredAuditController c({.enabled = false, .real_exec_enabled = true});
        auto p = c.plan_real_exec_skip(b16, Bp1sSkipSource::GrammarForced, false, ids, bytes, copied, "", &guard);
        require(!p.active && p.reason == Bp1sRejectReason::Disabled, "disabled when audit=0");
    }
    // Disabled when real_exec=0
    {
        Bp1sDeferredAuditController c({.enabled = true, .real_exec_enabled = false});
        auto p = c.plan_real_exec_skip(b16, Bp1sSkipSource::GrammarForced, false, ids, bytes, copied, "", &guard);
        require(!p.active && p.reason == Bp1sRejectReason::Disabled, "disabled when real_exec=0");
    }
    // Disabled when !deltalog_or_rollback_ok
    {
        Bp1sRealExecBounds b_no_rb = b16;
        b_no_rb.deltalog_or_rollback_ok = false;
        Bp1sDeferredAuditController c({.enabled = true, .real_exec_enabled = true});
        auto p = c.plan_real_exec_skip(b_no_rb, Bp1sSkipSource::GrammarForced, false, ids, bytes, copied, "", &guard);
        require(!p.active && p.reason == Bp1sRejectReason::Disabled, "disabled without rollback");
    }
    // Hard-kill inside [THINK] (both explicit flag and observed token ID 34/35)
    {
        Bp1sDeferredAuditController c({.enabled = true, .real_exec_enabled = true});
        auto p1 = c.plan_real_exec_skip(b16, Bp1sSkipSource::GrammarForced, true, ids, bytes, copied, "", &guard);
        require(!p1.active && p1.reason == Bp1sRejectReason::InThinkHardKill, "in_think flag hard-kill");
        c.observe_token(34);
        auto p2 = c.plan_real_exec_skip(b16, Bp1sSkipSource::GrammarForced, false, ids, bytes, copied, "", &guard);
        require(!p2.active && p2.reason == Bp1sRejectReason::InThinkHardKill, "observed <think> hard-kill");
        c.observe_token(35);
        auto p3 = c.plan_real_exec_skip(b16, Bp1sSkipSource::GrammarForced, false, ids, bytes, copied, "", &guard);
        require(p3.active && p3.l_skip == 12 && p3.total_m == 13 && p3.clamped_by_cap, "post-</think> active & clamped to 12");
        const std::array<int32_t, 4> tail = {1032, 1123, 1125, 1010};
        const int added = c.append_real_exec_tail(p3, b16, tail);
        require(added == 3 && p3.l_skip == 12 && p3.m_unc == 3 && p3.total_k == 15 && p3.total_m == 16,
                "tail clamped so total_m == 16");
    }
    // Span too short (L=3)
    {
        Bp1sDeferredAuditController c({.enabled = true, .real_exec_enabled = true});
        auto p = c.plan_real_exec_skip(
            b16, Bp1sSkipSource::GrammarForced, false,
            std::span<const int32_t>(ids.data(), 3),
            std::span<const std::string_view>(bytes.data(), 3),
            std::span<const bool>(copied.data(), 3), "", &guard);
        require(!p.active && p.reason == Bp1sRejectReason::SpanTooShort, "L=3 rejected");
    }
    // Bounds clamp tests: M=4 (fail-closed), M=8, M=32 (capped to 16)
    {
        Bp1sDeferredAuditController c({.enabled = true, .real_exec_enabled = true});
        Bp1sRealExecBounds b4 = b16; b4.verify_capacity = 3; b4.verify_buf_rows = 4;
        require(b4.max_verify_m_cap() == 4 && b4.max_draft_k_cap() == 3, "b4 cap");
        auto p4 = c.plan_real_exec_skip(b4, Bp1sSkipSource::GrammarForced, false, ids, bytes, copied, "", &guard);
        require(!p4.active && p4.reason == Bp1sRejectReason::SpanTooShort, "M=4 fail-closed for L_min=4");

        Bp1sRealExecBounds b8 = b16; b8.verify_capacity = 7; b8.verify_buf_rows = 8;
        require(b8.max_verify_m_cap() == 8 && b8.max_draft_k_cap() == 7, "b8 cap");
        auto p8 = c.plan_real_exec_skip(b8, Bp1sSkipSource::GrammarForced, false, ids, bytes, copied, "", &guard);
        require(p8.active && p8.l_skip == 7 && p8.total_k == 7 && p8.total_m == 8, "M=8 clamped cleanly");
        const std::array<int32_t, 3> tail = {1032, 1123, 1125};
        require(c.append_real_exec_tail(p8, b8, tail) == 0 && p8.total_m == 8, "M=8 tail never overflows");

        Bp1sRealExecBounds b32 = b16; b32.verify_capacity = 31; b32.verify_buf_rows = 32; b32.max_chunk_k = 32;
        require(b32.max_verify_m_cap() == 16 && b32.max_draft_k_cap() == 15, "M=32 capped to 16");
        auto p32 = c.plan_real_exec_skip(b32, Bp1sSkipSource::GrammarForced, false, ids, bytes, copied, "", &guard);
        require(p32.active && p32.l_skip == 12 && p32.total_m == 13, "M=32 l_skip capped to 12");
        require(c.append_real_exec_tail(p32, b32, tail) == 3 && p32.total_m == 16, "M=32 total_m capped to 16");
    }
    // BP-3 vetoes on real Tekken-v15 IDs
    {
        Bp1sDeferredAuditController c({.enabled = true, .real_exec_enabled = true});
        // Fused '<b' (55109) at index 6 -> safe prefix 0..5 (6 tokens), '<b' vetoed
        auto ids_ltb = ids; auto bytes_ltb = bytes;
        ids_ltb[6] = 55109; bytes_ltb[6] = "<b";
        auto p_ltb = c.plan_real_exec_skip(b16, Bp1sSkipSource::SpecSplice, false, ids_ltb, bytes_ltb, copied, "", &guard);
        require(p_ltb.active && p_ltb.l_skip == 6 && p_ltb.bp3_vetoes == 1u, "ID 55109 '<b' truncated before idx 6");

        // Fused '<b' (55109) at index 2 -> rejected (< 4)
        ids_ltb = ids; bytes_ltb = bytes;
        ids_ltb[2] = 55109; bytes_ltb[2] = "<b";
        auto p_ltb2 = c.plan_real_exec_skip(b16, Bp1sSkipSource::SpecSplice, false, ids_ltb, bytes_ltb, copied, "", &guard);
        require(!p_ltb2.active && p_ltb2.reason == Bp1sRejectReason::Bp3BpeVeto, "ID 55109 '<b' at idx 2 vetoes span");

        // Cross-token 'ad' (1329) + 'mit' (3895) at idx 5,6 even when copied=true
        auto ids_adm = ids; auto bytes_adm = bytes; auto cp_adm = copied;
        ids_adm[5] = 1329; bytes_adm[5] = "ad"; cp_adm[5] = true;
        ids_adm[6] = 3895; bytes_adm[6] = "mit"; cp_adm[6] = true;
        auto p_adm = c.plan_real_exec_skip(b16, Bp1sSkipSource::SuffixOrSam, false, ids_adm, bytes_adm, cp_adm, "", &guard);
        require(p_adm.active && p_adm.l_skip == 5 && p_adm.bp3_vetoes == 1u, "cross-token 'ad'+'mit' vetoed at idx 5");

        // Post-branch anchor 'if' (1414) at idx 4
        auto ids_if = ids; auto bytes_if = bytes;
        ids_if[4] = 1414; bytes_if[4] = "if";
        ids_if[5] = 1338; bytes_if[5] = " (";
        auto p_if = c.plan_real_exec_skip(b16, Bp1sSkipSource::SpecSplice, false, ids_if, bytes_if, copied, "", &guard);
        require(p_if.active && p_if.l_skip == 4 && p_if.bp3_vetoes == 1u, "branch anchor 'if' vetoed at idx 4");

        // Over-Copy trap: uncopied identifier ' ctx' (17507, copied=false) at idx 4
        auto ids_oc = ids; auto bytes_oc = bytes; auto cp_oc = copied;
        ids_oc[4] = 17507; bytes_oc[4] = " ctx"; cp_oc[4] = false;
        auto p_oc = c.plan_real_exec_skip(b16, Bp1sSkipSource::Clm, false, ids_oc, bytes_oc, cp_oc, "", &guard);
        require(p_oc.active && p_oc.l_skip == 4 && p_oc.bp3_vetoes == 1u, "uncopied ident vetoed at idx 4");

        // Sensitive key '"' + 'path' + '"' triggers quarantine on 'path' (tail='"', curr='path', next='"')
        auto ids_sq = ids; auto bytes_sq = bytes; auto cp_sq = copied;
        ids_sq[4] = 1034; bytes_sq[4] = "\"";
        ids_sq[5] = 8261; bytes_sq[5] = "path"; cp_sq[5] = true;
        ids_sq[6] = 1034; bytes_sq[6] = "\"";
        auto p_sq = c.plan_real_exec_skip(b16, Bp1sSkipSource::GrammarForced, false, ids_sq, bytes_sq, cp_sq, "", &guard);
        require(p_sq.active && p_sq.l_skip == 5 && p_sq.bp3_vetoes == 1u, "sensitive '\"path\"' quarantined");
    }
    std::cout << "[PASS] gates, M<=16 bounds clamping (4/8/16/32), and BP-3 real-LUT adversarial vetoes\n";
}

void test_exact_mid_span_rollback(const std::array<uint16_t, nefon::bp3::kVocabSize>& lut) {
    using namespace hf::nemochonk::bp1s;
    nefon::bp3::TekkenGuard guard(std::span<const uint16_t>{lut});
    Bp1sDeferredAuditController ctrl({.enabled = true, .real_exec_enabled = true, .min_skip = 4});
    Bp1sRealExecBounds bounds{
        .verify_capacity = 15, .verify_buf_rows = 17, .max_chunk_k = 16, .headroom_k = 64,
        .min_skip = 4, .max_skip_cap = 10, .max_m_unc = 3, .deltalog_or_rollback_ok = true};

    std::array<int32_t, 10> ids{};
    std::array<std::string_view, 10> bytes{};
    std::array<bool, 10> copied{};
    for (size_t i = 0; i < 10; ++i) {
        ids[i] = kJsonSafeTokens[i].id;
        bytes[i] = kJsonSafeTokens[i].bytes;
        copied[i] = kJsonSafeTokens[i].copied;
    }
    auto plan = ctrl.plan_real_exec_skip(bounds, Bp1sSkipSource::GrammarForced, false, ids, bytes, copied, "", &guard);
    require(plan.active && plan.l_skip == 10, "plan l_skip == 10");
    const std::array<int32_t, 3> tail = {1123, 1125, 1010};
    require(ctrl.append_real_exec_tail(plan, bounds, tail) == 3 && plan.total_k == 13 && plan.total_m == 14,
            "plan total_k==13 total_m==14");

    // Oracle agrees on 0..2, disagrees at j=3 (returns exact target token 55109 '<b'),
    // and differs on 4..12 — proving 0..2 + target(3) committed and 4..12 dropped.
    std::array<int32_t, 14> oracle{};
    for (int i = 0; i < 10; ++i) oracle[static_cast<size_t>(i)] = ids[static_cast<size_t>(i)];
    for (int j = 0; j < 3; ++j) oracle[static_cast<size_t>(10 + j)] = tail[static_cast<size_t>(j)];
    oracle[3] = 55109;
    oracle[4] = 6260;
    oracle[13] = 1010;

    ToyKvEngine eng;
    const int base_pos = 128;
    const int32_t pending = 1123;
    eng.reset(base_pos);
    const auto out = ctrl.execute_real_exec_round(
        base_pos, pending, plan,
        [&](int32_t ptok, std::span<const int32_t> dspan) {
            return eng.verify_greedy(ptok, dspan, oracle);
        });

    require(!out.all_ok && out.rollback_invoked, "mid-span rollback triggered");
    require(out.first_mismatch_idx == 3 && out.verified_ok_count == 3 && out.accepted_total == 3,
            "exact rollback idx 3");
    require(out.rollback_to_pos == base_pos + 3 && out.oracle_token == 55109,
            "exact rollback target & oracle token");
    require(eng.pos == base_pos + 1 + 3, "KV cursor == base_pos + 4");
    require(eng.kv_tokens[base_pos] == pending &&
            eng.kv_tokens[base_pos + 1] == ids[0] &&
            eng.kv_tokens[base_pos + 2] == ids[1] &&
            eng.kv_tokens[base_pos + 3] == ids[2],
            "committed tokens exactly 0..2 (4..12 dropped)");

    // Trailing uncertain mismatch at j=11 (all 10 skipped OK, unc[0] OK, unc[1] rejected)
    for (int i = 0; i < 10; ++i) oracle[static_cast<size_t>(i)] = ids[static_cast<size_t>(i)];
    oracle[10] = tail[0];
    oracle[11] = 6260;
    eng.reset(base_pos);
    const auto out2 = ctrl.execute_real_exec_round(
        base_pos, pending, plan,
        [&](int32_t ptok, std::span<const int32_t> dspan) {
            return eng.verify_greedy(ptok, dspan, oracle);
        });
    require(!out2.all_ok && out2.rollback_invoked && out2.verified_ok_count == 10 &&
            out2.first_mismatch_idx == 11 && out2.oracle_token == 6260 && eng.pos == base_pos + 1 + 11,
            "trailing unc mismatch exact rollback");

    std::cout << "[PASS] exact mid-span rollback (j=3/10 skipped -> commits 0..2 + oracle[3], drops 4..12) & tail rollback\n";
}

void test_5000_steps_tvd0_and_round_reduction(const std::array<uint16_t, nefon::bp3::kVocabSize>& lut) {
    using namespace hf::nemochonk::bp1s;
    nefon::bp3::TekkenGuard guard(std::span<const uint16_t>{lut});
    Bp1sDeferredAuditController ctrl({.enabled = true, .real_exec_enabled = true, .min_skip = 4});
    const Bp1sRealExecBounds bounds{
        .verify_capacity = 15, .verify_buf_rows = 17, .max_chunk_k = 16, .headroom_k = 4096,
        .min_skip = 4, .max_skip_cap = 12, .max_m_unc = 3, .deltalog_or_rollback_ok = true};

    uint64_t rng = 0xDEADBEEFCAFE1234ULL;
    int oracle_mismatches = 0;
    int rollbacks = 0;
    uint64_t json_tokens = 0, json_bp1s_rounds = 0, json_k3_rounds = 0;
    uint64_t copy_tokens = 0, copy_bp1s_rounds = 0, copy_k3_rounds = 0;

    auto run_greedy_trace = [&](const std::array<TokSample, 16>& alpha, int total_steps,
                                uint64_t fault_pct, uint64_t& out_toks,
                                uint64_t& out_bp1s_rounds, uint64_t& out_k3_rounds,
                                Bp1sSkipSource src) {
        std::vector<int32_t> target_stream(static_cast<size_t>(total_steps + 32));
        for (size_t i = 0; i < target_stream.size(); ++i) {
            target_stream[i] = alpha[i % alpha.size()].id;
        }
        // Inject occasional target mismatches against the draft stream (simulated oracle divergence).
        std::vector<int32_t> oracle_stream = target_stream;
        for (int i = 0; i < total_steps; ++i) {
            if (fault_pct > 0 && (xorshift64(rng) % 100u) < fault_pct) {
                oracle_stream[static_cast<size_t>(i)] = 55109;  // oracle diverges from safe draft
            }
        }

        // 1. Run step-by-step exact AR oracle
        std::vector<int32_t> ar_emitted;
        ar_emitted.reserve(static_cast<size_t>(total_steps));
        for (int i = 0; i < total_steps; ++i) {
            ar_emitted.push_back(oracle_stream[static_cast<size_t>(i)]);
        }

        // 2. Run real piggybacked BP-1S M<=16 execution
        std::vector<int32_t> bp_emitted;
        bp_emitted.reserve(static_cast<size_t>(total_steps));
        ToyKvEngine eng;
        eng.reset(64);
        int cur = 0;
        uint64_t rounds = 0;
        while (cur < total_steps) {
            const int rem = total_steps - cur;
            const int cand_n = std::min(12, rem);
            std::array<int32_t, 12> cids{};
            std::array<std::string_view, 12> cbytes{};
            std::array<bool, 12> ccp{};
            for (int i = 0; i < cand_n; ++i) {
                const auto& tok = alpha[static_cast<size_t>(cur + i) % alpha.size()];
                cids[static_cast<size_t>(i)] = tok.id;
                cbytes[static_cast<size_t>(i)] = tok.bytes;
                ccp[static_cast<size_t>(i)] = tok.copied;
            }
            const int32_t pending = (cur == 0) ? 1123 : bp_emitted.back();
            Bp1sRealExecBounds step_b = bounds;
            step_b.headroom_k = std::max(0, rem - 1);
            auto plan = ctrl.plan_real_exec_skip(
                step_b, src, false,
                std::span<const int32_t>(cids.data(), static_cast<size_t>(cand_n)),
                std::span<const std::string_view>(cbytes.data(), static_cast<size_t>(cand_n)),
                std::span<const bool>(ccp.data(), static_cast<size_t>(cand_n)),
                "", &guard);
            if (!plan.active) {
                // Fallback M=1 exact AR step
                bp_emitted.push_back(oracle_stream[static_cast<size_t>(cur)]);
                ++cur;
                ++rounds;
                continue;
            }
            // Append up to 3 trailing uncertain drafts from the stream
            const int tail_avail = std::min(3, std::max(0, rem - plan.l_skip));
            std::array<int32_t, 3> tail{};
            for (int j = 0; j < tail_avail; ++j) {
                tail[static_cast<size_t>(j)] = target_stream[static_cast<size_t>(cur + plan.l_skip + j)];
            }
            (void)ctrl.append_real_exec_tail(
                plan, step_b, std::span<const int32_t>(tail.data(), static_cast<size_t>(tail_avail)));
            std::array<int32_t, 16> step_oracle{};
            for (int r = 0; r <= plan.total_k; ++r) {
                step_oracle[static_cast<size_t>(r)] = oracle_stream[static_cast<size_t>(cur + r)];
            }
            const int base_pos = eng.pos;
            const auto out = ctrl.execute_real_exec_round(
                base_pos, pending, plan,
                [&](int32_t ptok, std::span<const int32_t> dspan) {
                    return eng.verify_greedy(ptok, dspan, step_oracle);
                });
            ++rounds;
            if (out.rollback_invoked) ++rollbacks;
            for (int i = 0; i < out.accepted_total && cur < total_steps; ++i) {
                bp_emitted.push_back(plan.draft_tokens[static_cast<size_t>(i)]);
                ++cur;
            }
            if (cur < total_steps) {
                bp_emitted.push_back(out.oracle_token);
                ++cur;
            }
        }

        // 3. Measure baseline K=3 (M=4) speculative verify rounds on identical oracle_stream
        uint64_t k3_rounds = 0;
        int k3_cur = 0;
        while (k3_cur < total_steps) {
            const int k = std::min(3, total_steps - k3_cur);
            int acc = 0;
            while (acc < k && target_stream[static_cast<size_t>(k3_cur + acc)] ==
                                  oracle_stream[static_cast<size_t>(k3_cur + acc)]) {
                ++acc;
            }
            k3_cur += acc + 1;
            ++k3_rounds;
        }

        require(bp_emitted.size() == ar_emitted.size(), "emitted len matches AR");
        for (size_t i = 0; i < ar_emitted.size(); ++i) {
            if (bp_emitted[i] != ar_emitted[i]) ++oracle_mismatches;
        }
        out_toks = static_cast<uint64_t>(total_steps);
        out_bp1s_rounds = rounds;
        out_k3_rounds = k3_rounds;
    };

    // 2,000 structured JSON steps (pure deterministic safe chains, 0% fault)
    run_greedy_trace(kJsonSafeTokens, 2000, 0u, json_tokens, json_bp1s_rounds, json_k3_rounds,
                     Bp1sSkipSource::GrammarForced);
    // 1,500 code copy / SpecSplice steps (with 2% injected oracle mismatches for rollback coverage)
    run_greedy_trace(kCodeCopySafeTokens, 1500, 2u, copy_tokens, copy_bp1s_rounds, copy_k3_rounds,
                     Bp1sSkipSource::SpecSplice);

    // 1,500 coupled-DICE (T > 0) mismatch steps against exact per-row target distribution
    constexpr int kDiceSteps = 1500;
    const std::array<double, 6> target_p = {0.40, 0.24, 0.14, 0.10, 0.07, 0.05};
    std::array<int, 6> dice_hist{};
    int dice_rollbacks = 0;
    for (int s = 0; s < kDiceSteps; ++s) {
        const int l_skip = 4 + static_cast<int>(xorshift64(rng) % 9u);  // [4..12]
        const int m_unc = std::min(3, 15 - l_skip);
        std::array<int32_t, 12> skip_toks{};
        std::array<int32_t, 3> unc_toks{};
        std::array<uint64_t, 15> seeds{};
        for (int i = 0; i < l_skip; ++i) skip_toks[static_cast<size_t>(i)] = static_cast<int32_t>((s + i) % 6);
        for (int j = 0; j < m_unc; ++j) unc_toks[static_cast<size_t>(j)] = static_cast<int32_t>(j % 6);
        for (int r = 0; r < l_skip + m_unc; ++r) seeds[static_cast<size_t>(r)] = xorshift64(rng);
        int rb_pos = -1;
        const auto out = ctrl.audit_coupled_dice(
            512, l_skip,
            std::span<const int32_t>(skip_toks.data(), static_cast<size_t>(l_skip)),
            m_unc,
            std::span<const int32_t>(unc_toks.data(), static_cast<size_t>(m_unc)),
            std::span<const uint64_t>(seeds.data(), static_cast<size_t>(l_skip + m_unc)),
            [&](int) -> std::span<const double> { return target_p; },
            [&](int target_pos) { rb_pos = target_pos; });
        int32_t oracle0 = -1;
        const bool ok0 = verify_coupled_dice_step(skip_toks[0], target_p, seeds[0], oracle0);
        const int32_t got0 = (out.first_mismatch_idx == 0) ? out.oracle_token : skip_toks[0];
        if (got0 != oracle0 || (!ok0 && (!out.rollback_invoked || rb_pos != 512))) {
            ++oracle_mismatches;
        }
        if (out.rollback_invoked) {
            ++dice_rollbacks;
            if (rb_pos != 512 + out.first_mismatch_idx) ++oracle_mismatches;
        }
        ++dice_hist[static_cast<size_t>(got0)];
    }

    double emp_tvd = 0.0;
    for (size_t k = 0; k < 6; ++k) {
        emp_tvd += std::abs(static_cast<double>(dice_hist[k]) / static_cast<double>(kDiceSteps) - target_p[k]);
    }
    emp_tvd *= 0.5;

    const double json_red = static_cast<double>(json_k3_rounds) / static_cast<double>(json_bp1s_rounds);
    const double copy_red = static_cast<double>(copy_k3_rounds) / static_cast<double>(copy_bp1s_rounds);
    const double comb_red = static_cast<double>(json_k3_rounds + copy_k3_rounds) /
                            static_cast<double>(json_bp1s_rounds + copy_bp1s_rounds);

    require(oracle_mismatches == 0, "TVD=0 oracle_mismatches must be 0");
    require(json_red >= 3.0 && json_red <= 4.1, "JSON round reduction >= 3.0x");
    require(copy_red >= 2.5, "code copy (2% fault) round reduction >= 2.5x");
    require(comb_red >= 3.0, "combined round reduction >= 3.0x");
    require(emp_tvd < 0.04, "coupled DICE empirical TVD within sampling bound");

    // Also measure pure 0%-fault code copy round reduction for exact 3.0-4.0x comparison
    uint64_t copy0_toks = 0, copy0_bp1s = 0, copy0_k3 = 0;
    run_greedy_trace(kCodeCopySafeTokens, 1500, 0u, copy0_toks, copy0_bp1s, copy0_k3,
                     Bp1sSkipSource::SpecSplice);
    const double copy0_red = static_cast<double>(copy0_k3) / static_cast<double>(copy0_bp1s);
    require(copy0_red >= 3.0 && copy0_red <= 4.1, "clean code copy round reduction >= 3.0x");

    std::cout << "[PASS] 5000-step TVD=0 equivalence & round reduction:"
              << " json_toks=" << json_tokens
              << " json_rounds=" << json_bp1s_rounds << "_vs_k3_" << json_k3_rounds
              << " (" << json_red << "x)"
              << " copy2pct_toks=" << copy_tokens
              << " copy2pct_rounds=" << copy_bp1s_rounds << "_vs_k3_" << copy_k3_rounds
              << " (" << copy_red << "x, rollbacks=" << rollbacks << ")"
              << " copy0pct_rounds=" << copy0_bp1s << "_vs_k3_" << copy0_k3
              << " (" << copy0_red << "x)"
              << " combined_2pct=" << comb_red << "x"
              << " dice_steps=" << kDiceSteps
              << " dice_rollbacks=" << dice_rollbacks
              << " emp_tvd=" << emp_tvd
              << " oracle_mismatches=" << oracle_mismatches << "\n";
}

}  // namespace

int main() {
    auto lut = std::make_unique<std::array<uint16_t, nefon::bp3::kVocabSize>>();
    nefon::bp3::LutStatus st = nefon::bp3::LutStatus::WrongSize;
    require(nefon::bp3::load_lut_file(kRealBp3LutPath, *lut, &st) && st == nefon::bp3::LutStatus::Ok,
            "failed to load real bp3_tekken_v15_safety_lut.bin");
    std::cout << "[PASS] loaded real BP-3 LUT (" << nefon::bp3::kLutBytes << " B) from "
              << kRealBp3LutPath << "\n";

    test_settings_registry();
    test_gates_bounds_and_vetoes(*lut);
    test_exact_mid_span_rollback(*lut);
    test_5000_steps_tvd0_and_round_reduction(*lut);
    std::cout << "[ALL PASS] test_w108_d_bp1s_real_exec_cpu\n";
    return 0;
}
