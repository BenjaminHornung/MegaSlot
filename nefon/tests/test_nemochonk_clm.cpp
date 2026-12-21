// Standalone CPU unit tests for Phase 2B/3 Unified 2-Tier .clm Sidecar.
// Exit code: 0 = passed, 1 = failed.

#include "nemochonk_clm_sidecar.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace hf::nemochonk;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

double sigmoid_d(double x) {
    return (x >= 0.0) ? (1.0 / (1.0 + std::exp(-x)))
                      : (std::exp(x) / (1.0 + std::exp(x)));
}

double logit_d(double p) {
    return std::log(p / (1.0 - p));
}

std::filesystem::path make_temp_path(const char* name) {
    auto dir = std::filesystem::temp_directory_path() / "nefon_test_clm";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return dir / name;
}

void cleanup_file(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

void test_layout_and_sizes() {
    std::printf("struct layout and cacheline alignment\n");
    static_assert(sizeof(ClmRecord) == 64, "ClmRecord must be 64 bytes");
    static_assert(alignof(ClmRecord) == 64, "ClmRecord must be 64-byte aligned");
    static_assert(sizeof(ClmHeader) == 64, "ClmHeader must be 64 bytes");
    check(sizeof(ClmRecord) == 64, "sizeof(ClmRecord) == 64");
    check(alignof(ClmRecord) == 64, "alignof(ClmRecord) == 64");
    check(sizeof(ClmHeader) == 64, "sizeof(ClmHeader) == 64");
}

void test_hash_collision_rejection() {
    std::printf("hash collision rejection (same tag64, different exact_tail)\n");
    ClmConfig cfg{};
    cfg.initial_capacity = 64;
    ClmSidecar sidecar(cfg);

    const int32_t real_ctx[6] = {10, 20, 30, 40, 50, 60};
    const int32_t evil_ctx[6] = {10, 20, 1, 2, 3, 4}; // sorts BEFORE real_ctx tail in Tier-2
    const uint64_t forced_tag = compute_clm_tag64(0, real_ctx, 6);

    // Insert a record whose tag64 intentionally collides with real_ctx, but with
    // evil_ctx's exact_tail -> querying real_ctx MUST NOT match!
    ClmRecord collided{};
    collided.tag64 = forced_tag;
    fill_clm_exact_tail(evil_ctx, 6, collided.exact_tail);
    collided.spec_tokens[0] = 777;
    collided.spec_tokens[1] = 778;
    collided.spec_len = 2;
    collided.target_token = 888;
    collided.clm_fires = 20;
    collided.clm_successes = 20;
    collided.suffix_len = 6;
    collided.flags = static_cast<uint8_t>(kClmFlagSpec | kClmFlagResidual);
    collided.scope_id = 0;
    sidecar.upsert_record(collided);

    int32_t draft[6]{};
    int draft_len = 0;
    check(!sidecar.query_suffix_draft(real_ctx, 6, 0, 6, draft, draft_len) && draft_len == 0,
          "Phase A rejects same tag64 with mismatched exact_tail");

    ClmControlDenylist deny;
    int32_t target_tok = -1;
    float delta = -1.0f;
    auto p_low = [](int32_t) { return 0.1f; };
    check(!sidecar.query_logit_override(real_ctx, 6, 0, false, p_low, deny, target_tok, delta) &&
              delta == 0.0f && target_tok == -1,
          "Phase B rejects same tag64 with mismatched exact_tail");

    // evil_ctx with matching tail won't match because tag64 differs from compute_clm_tag64(evil_ctx).
    check(!sidecar.query_suffix_draft(evil_ctx, 6, 0, 6, draft, draft_len),
          "evil_ctx does not match forced foreign tag64");

    // Also verify Tier-2 cold table collision rejection when two records share tag64.
    ClmRecord true_rec{};
    true_rec.tag64 = forced_tag;
    fill_clm_exact_tail(real_ctx, 6, true_rec.exact_tail);
    true_rec.spec_tokens[0] = 42;
    true_rec.spec_len = 1;
    true_rec.suffix_len = 6;
    true_rec.flags = kClmFlagSpec;
    true_rec.scope_id = 0;

    const auto cold_path = make_temp_path("collision_tier2.clm");
    std::string err;
    check(ClmSidecar::write_cold_tier2_atomic(cold_path.string(), {collided, true_rec}, 1024, 0xABC, &err),
          "write Tier-2 file with colliding tag64 entries");
    sidecar.clear_tier1();
    check(sidecar.attach_cold_tier2(cold_path.string(), &err),
          "attach Tier-2 file with colliding tag64 entries");
    check(sidecar.query_suffix_draft(real_ctx, 6, 0, 6, draft, draft_len) &&
              draft_len == 1 && draft[0] == 42,
          "Tier-2 linear scan disambiguates identical tag64 by exact_tail");
    sidecar.detach_cold_tier2();
    cleanup_file(cold_path);
}

void test_phase_a_suffix_spec_and_backoff() {
    std::printf("Phase A suffix-spec learning, 6-token draft, scope fallback, adaptive backoff\n");
    ClmConfig cfg{};
    cfg.initial_capacity = 128;
    ClmSidecar sidecar(cfg);

    // 10 tokens: suffix len 4 [1,2,3,4] -> next 6 tokens [5,6,7,8,9,10]
    const int32_t seq[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    sidecar.record_committed_tokens(seq, 10, /*scope_id=*/7);

    const int32_t query[4] = {1, 2, 3, 4};
    int32_t draft[6]{};
    int draft_len = 0;
    size_t matched_len = 0;
    uint8_t matched_scope = 0;

    check(sidecar.query_suffix_draft(query, 4, 7, 6, draft, draft_len, 0.55f, &matched_len, &matched_scope),
          "scoped query hits learned 4-token suffix");
    check(draft_len == 6 && matched_len == 4 && matched_scope == 7,
          "returns full 6-token draft from scope 7");
    bool exact_tokens = (draft_len == 6);
    for (int i = 0; i < 6 && exact_tokens; ++i) {
        if (draft[i] != seq[4 + i]) exact_tokens = false;
    }
    check(exact_tokens, "drafted 6 continuation tokens match committed sequence exactly");

    // Global fallback test: learn in scope 0, query in scope 9.
    const int32_t gseq[10] = {20, 21, 22, 23, 24, 25, 26, 27, 28, 29};
    sidecar.record_committed_tokens(gseq, 10, /*scope_id=*/0);
    const int32_t gquery[4] = {20, 21, 22, 23};
    check(sidecar.query_suffix_draft(gquery, 4, 9, 6, draft, draft_len, 0.55f, &matched_len, &matched_scope) &&
              matched_scope == 0 && draft_len == 6 && draft[0] == 24,
          "scoped miss falls back cleanly to global scope_id=0");

    // Longest-suffix-first test: 12-token sequence overrides shorter 4-token suffix.
    const int32_t lseq[14] = {100, 101, 102, 103, 104, 105, 106, 107, 1, 2, 3, 4, 900, 901};
    sidecar.record_committed_tokens(lseq, 14, /*scope_id=*/7);
    check(sidecar.query_suffix_draft(lseq, 12, 7, 6, draft, draft_len, 0.55f, &matched_len, &matched_scope) &&
              matched_len == 12 && draft_len == 2 && draft[0] == 900 && draft[1] == 901,
          "longest-suffix-first selects L=12 over shorter L=4");

    // Adaptive rejection backoff: 3 rejections still draft (spec_hits < 4);
    // 4th rejection drops rate to 0/4 < 0.55 -> suppressed!
    for (int i = 0; i < 3; ++i) {
        check(sidecar.record_draft_outcome(query, 4, 7, false), "record rejection outcome");
    }
    check(sidecar.query_suffix_draft(query, 4, 7, 6, draft, draft_len),
          "still drafts when spec_hits == 3 (< 4 gate threshold)");
    check(sidecar.record_draft_outcome(query, 4, 7, false), "record 4th rejection outcome");
    check(!sidecar.query_suffix_draft(query, 4, 7, 6, draft, draft_len) && draft_len == 0,
          "adaptive gate skips continuation when spec_hits >= 4 and accept_rate < 0.55");

    // Recover accept rate above 0.55 (need >= 5 accepts out of 9 -> 5/9 = 0.5556).
    for (int i = 0; i < 5; ++i) {
        sidecar.record_draft_outcome(query, 4, 7, true);
    }
    check(sidecar.query_suffix_draft(query, 4, 7, 6, draft, draft_len),
          "draft re-enabled once acceptance rate recovers >= 0.55");
}

void test_phase_b_wilson_and_optimal_delta() {
    std::printf("Phase B Wilson LCB, exact t* = pi_lb logit delta, denylist, AnswerOnly, No-Op\n");

    check(wilson_lcb(0, 0) == 0.0f, "wilson_lcb(0, 0) == 0");
    check(wilson_lcb(0, 10) == 0.0f, "wilson_lcb(0, 10) == 0");
    const float lb_20_20 = wilson_lcb(20, 20, 1.96f);
    // Analytical for p=1: n / (n + z^2) = 20 / (20 + 3.8416) = 0.838870...
    const float expected_20 = static_cast<float>(20.0 / (20.0 + 1.96 * 1.96));
    check(std::fabs(lb_20_20 - expected_20) < 1e-5f, "wilson_lcb(20, 20) matches analytical n/(n+z^2)");

    // Exact probability calibration: |sigmoid(logit(p_base) + delta) - pi_lb| < 1e-5
    const float test_pairs[][2] = {
        {0.05f, 0.80f},
        {0.15f, 0.78f},
        {0.40f, 0.85f},
        {0.60f, 0.90f},
    };
    bool all_exact = true;
    for (const auto& pair : test_pairs) {
        const float p = pair[0];
        const float pi_lb = pair[1];
        const float delta = compute_optimal_logit_delta(p, pi_lb, /*max_delta=*/12.0f);
        const double recovered = sigmoid_d(logit_d(p) + static_cast<double>(delta));
        if (std::fabs(recovered - static_cast<double>(pi_lb)) >= 1e-5) {
            all_exact = false;
        }
    }
    check(all_exact, "|sigmoid(logit(p_base) + delta) - pi_lb| < 1e-5 across test grid");

    // No-Op checks
    check(compute_optimal_logit_delta(0.85f, 0.80f) == 0.0f, "delta == 0 when pi_lb < p_base");
    check(compute_optimal_logit_delta(0.80f, 0.80f) == 0.0f, "delta == 0 when pi_lb == p_base");
    check(compute_optimal_logit_delta(0.9999995f, 1.0f) == 0.0f, "delta == 0 when p_base >= 1 - 1e-6");
    check(compute_optimal_logit_delta(0.1f, 0.0f) == 0.0f, "delta == 0 when pi_lb <= 1e-6");

    // Control-token denylist enforcement: [THINK]=34, [/THINK]=35, [EOS]=2
    ClmControlDenylist deny{34, 35, 2};
    ClmSidecar sidecar;
    const int32_t ctx[4] = {300, 301, 302, 303};

    check(!sidecar.record_counterfactual_fix(ctx, 4, 0, 34, true, false, false, deny),
          "denylist rejects [THINK]=34 on record");
    check(!sidecar.record_counterfactual_fix(ctx, 4, 0, 35, true, false, false, deny),
          "denylist rejects [/THINK]=35 on record");
    check(!sidecar.record_counterfactual_fix(ctx, 4, 0, 2, true, false, false, deny),
          "denylist rejects [EOS]=2 on record");

    // Also test denylist on query (e.g. if a record entered via cold file).
    ClmRecord bad_rec{};
    bad_rec.tag64 = compute_clm_tag64(0, ctx, 4);
    fill_clm_exact_tail(ctx, 4, bad_rec.exact_tail);
    bad_rec.target_token = 35;
    bad_rec.clm_fires = 25;
    bad_rec.clm_successes = 25;
    bad_rec.suffix_len = 4;
    bad_rec.flags = kClmFlagResidual;
    sidecar.upsert_record(bad_rec);

    int32_t out_tok = -1;
    float out_delta = -1.0f;
    auto p_02 = [](int32_t) { return 0.2f; };
    check(!sidecar.query_logit_override(ctx, 4, 0, false, p_02, deny, out_tok, out_delta) &&
              out_delta == 0.0f && out_tok == -1,
          "denylist rejects [/THINK]=35 on query");

    // AnswerOnly phase gating & verified firing.
    sidecar.clear_tier1();
    const int32_t ans_ctx[4] = {400, 401, 402, 403};
    for (int i = 0; i < 20; ++i) {
        check(sidecar.record_counterfactual_fix(ans_ctx, 4, 0, 555, true, /*answer_only=*/true, true, deny),
              "record verified AnswerOnly residual fix");
    }
    check(!sidecar.query_logit_override(ans_ctx, 4, 0, /*in_think=*/true, p_02, deny, out_tok, out_delta) &&
              out_delta == 0.0f && out_tok == -1,
          "AnswerOnly entry is blocked when in_think=true");

    check(sidecar.query_logit_override(ans_ctx, 4, 0, /*in_think=*/false, p_02, deny, out_tok, out_delta) &&
              out_tok == 555,
          "AnswerOnly entry fires when in_think=false");
    const double post_p = sigmoid_d(logit_d(0.2) + static_cast<double>(out_delta));
    check(std::fabs(post_p - static_cast<double>(expected_20)) < 1e-5,
          "fired delta moves p_base=0.2 exactly to wilson_lcb(20, 20)");

    // No-Op when pi_lb <= p_base.
    auto p_high = [](int32_t) { return 0.90f; };
    check(!sidecar.query_logit_override(ans_ctx, 4, 0, false, p_high, deny, out_tok, out_delta) &&
              out_delta == 0.0f && out_tok == -1,
          "query returns false (exact No-Op) when pi_lb <= p_base");

    // Evidence floor guard: 2/2 < min_evidence(3) must not fire.
    const int32_t low_ctx[4] = {500, 501, 502, 503};
    sidecar.record_counterfactual_fix(low_ctx, 4, 0, 666, true, false, false, deny);
    sidecar.record_counterfactual_fix(low_ctx, 4, 0, 666, true, false, false, deny);
    check(!sidecar.query_logit_override(low_ctx, 4, 0, false, p_02, deny, out_tok, out_delta) &&
              out_delta == 0.0f,
          "clm_fires < min_evidence(3) blocks firing");
}

void test_persistence_and_two_tier() {
    std::printf("Tier-1 atomic save/reload and Tier-2 cold sorted .clm attach/fallback\n");
    const auto t1_path = make_temp_path("tier1_snapshot.clm");
    const auto t2_path = make_temp_path("tier2_cold.clm");
    std::string err;

    ClmControlDenylist deny{2, 34, 35};
    {
        ClmConfig cfg{};
        cfg.initial_capacity = 64;
        cfg.vocab_size = 262144;
        cfg.model_hash64 = 0x123456789ABCDEF0ULL;
        ClmSidecar writer(cfg);

        const int32_t seq[10] = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        writer.record_committed_tokens(seq, 10, 3);
        const int32_t res_ctx[4] = {70, 71, 72, 73};
        for (int i = 0; i < 16; ++i) {
            writer.record_counterfactual_fix(res_ctx, 4, 3, 999, true, true, true, deny);
        }

        check(writer.save_tier1_atomic(t1_path.string(), &err),
              "save_tier1_atomic succeeds");
    }

    {
        ClmConfig cfg{};
        cfg.initial_capacity = 64;
        ClmSidecar reader(cfg);
        check(reader.load_tier1(t1_path.string(), &err), "load_tier1 succeeds");
        check(reader.vocab_size() == 262144 && reader.model_hash64() == 0x123456789ABCDEF0ULL,
              "load_tier1 restores header metadata");

        const int32_t q[4] = {11, 12, 13, 14};
        int32_t draft[6]{};
        int draft_len = 0;
        check(reader.query_suffix_draft(q, 4, 3, 6, draft, draft_len) &&
                  draft_len == 6 && draft[0] == 15 && draft[5] == 20,
              "reloaded Tier-1 serves Phase A suffix draft");

        const int32_t res_ctx[4] = {70, 71, 72, 73};
        int32_t out_tok = -1;
        float out_delta = 0.0f;
        check(reader.query_logit_override(res_ctx, 4, 3, false,
                                          [](int32_t) { return 0.1f; },
                                          deny, out_tok, out_delta) &&
                  out_tok == 999 && out_delta > 0.0f,
              "reloaded Tier-1 serves Phase B residual override");
    }

    // Tier-2 cold sorted .clm attach + fallback + Tier-1 CoW rejection shadow.
    {
        std::vector<ClmRecord> cold_recs;
        const int32_t cold_ctx[4] = {80, 81, 82, 83};
        ClmRecord cold_spec{};
        cold_spec.tag64 = compute_clm_tag64(0, cold_ctx, 4);
        fill_clm_exact_tail(cold_ctx, 4, cold_spec.exact_tail);
        cold_spec.spec_tokens[0] = 84;
        cold_spec.spec_tokens[1] = 85;
        cold_spec.spec_tokens[2] = 86;
        cold_spec.spec_len = 3;
        cold_spec.suffix_len = 4;
        cold_spec.flags = kClmFlagSpec;
        cold_spec.scope_id = 0;
        cold_recs.push_back(cold_spec);

        const int32_t cold_res_ctx[5] = {90, 91, 92, 93, 94};
        ClmRecord cold_res{};
        cold_res.tag64 = compute_clm_tag64(2, cold_res_ctx, 5);
        fill_clm_exact_tail(cold_res_ctx, 5, cold_res.exact_tail);
        cold_res.target_token = 1234;
        cold_res.clm_fires = 20;
        cold_res.clm_successes = 20;
        cold_res.suffix_len = 5;
        cold_res.flags = static_cast<uint8_t>(kClmFlagResidual | kClmFlagVerifiedRecipe);
        cold_res.scope_id = 2;
        cold_recs.push_back(cold_res);

        check(ClmSidecar::write_cold_tier2_atomic(t2_path.string(), cold_recs, 262144, 0xCAFEBABEULL, &err),
              "write_cold_tier2_atomic succeeds");

        ClmSidecar sidecar;
        check(sidecar.attach_cold_tier2(t2_path.string(), &err),
              "attach_cold_tier2 succeeds");
        check(sidecar.has_tier2() && sidecar.tier2_size() == 2 && sidecar.tier1_size() == 0,
              "Tier-2 attached with 2 cold records while Tier-1 is empty");

        int32_t draft[6]{};
        int draft_len = 0;
        check(sidecar.query_suffix_draft(cold_ctx, 4, 5, 6, draft, draft_len) &&
                  draft_len == 3 && draft[0] == 84 && draft[2] == 86,
              "Tier-2 serves global fallback Phase A draft");

        int32_t out_tok = -1;
        float out_delta = 0.0f;
        check(sidecar.query_logit_override(cold_res_ctx, 5, 2, true,
                                           [](int32_t) { return 0.1f; },
                                           deny, out_tok, out_delta) &&
                  out_tok == 1234 && out_delta > 0.0f,
              "Tier-2 serves Phase B residual override");

        // Rejecting the cold draft 4 times promotes it to Tier-1 and shadows the cold entry.
        for (int i = 0; i < 4; ++i) {
            check(sidecar.record_draft_outcome(cold_ctx, 4, 0, false),
                  "record_draft_outcome promotes/updates cold spec record");
        }
        check(!sidecar.query_suffix_draft(cold_ctx, 4, 5, 6, draft, draft_len),
              "Tier-1 promoted rejection shadows Tier-2 cold spec entry");

        sidecar.detach_cold_tier2();
        check(!sidecar.has_tier2() && sidecar.tier2_size() == 0,
              "detach_cold_tier2 clears mapping");
    }

    cleanup_file(t1_path);
    cleanup_file(t2_path);
}

void test_p1_halving_merge_vocab_and_hardening() {
    std::printf("P1/P2 hardening: halving, Tier-2 merge, vocab guards, 0-rec attach, eviction, header checksum\n");
    std::string err;
    ClmControlDenylist deny{2, 34, 35};

    // P1-1: Counter halving at UINT16_MAX preserves ratio (no drift toward 1.0).
    {
        const auto p = make_temp_path("p1_halving.clm");
        ClmSidecar sidecar;
        const int32_t ctx[4] = {10, 11, 12, 13};
        ClmRecord rec{};
        rec.tag64 = compute_clm_tag64(0, ctx, 4);
        fill_clm_exact_tail(ctx, 4, rec.exact_tail);
        rec.spec_tokens[0] = 14;
        rec.spec_len = 1;
        rec.spec_hits = 65535;
        rec.spec_accepts = 32768;
        rec.target_token = 50;
        rec.clm_fires = 65535;
        rec.clm_successes = 32768;
        rec.suffix_len = 4;
        rec.flags = static_cast<uint8_t>(kClmFlagSpec | kClmFlagResidual);
        sidecar.upsert_record(rec);

        check(sidecar.record_draft_outcome(ctx, 4, 0, false), "draft outcome at UINT16_MAX");
        check(sidecar.record_counterfactual_fix(ctx, 4, 0, 50, true, false, false, deny),
              "residual update at UINT16_MAX");

        check(sidecar.save_tier1_atomic(p.string(), &err), "save halved record");
        std::ifstream f(p, std::ios::binary);
        ClmHeader hdr{};
        ClmRecord saved{};
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        f.read(reinterpret_cast<char*>(&saved), sizeof(saved));
        f.close();
        check(saved.spec_hits == 32768 && saved.spec_accepts == 16384,
              "spec counters halve cleanly at UINT16_MAX (65535,32768 + reject -> 32768,16384)");
        check(saved.clm_fires == 32768 && saved.clm_successes == 16385,
              "residual counters halve cleanly at UINT16_MAX (65535,32768 + success -> 32768,16385)");

        int32_t out_tok = -1;
        float out_delta = 0.0f;
        check(!sidecar.query_logit_override(ctx, 4, 0, false,
                                            [](int32_t) { return 0.1f; },
                                            deny, out_tok, out_delta),
              "halved 16385/32768 ratio does not drift to 1.0 or pass min_pi_lb=0.75");
        cleanup_file(p);
    }

    // P1-2: Tier-2 residual preserved when Tier-1 already holds a spec-only entry on same suffix.
    {
        const auto p = make_temp_path("p1_merge.clm");
        const int32_t seq[6] = {21, 22, 23, 24, 25, 26};
        ClmRecord cold{};
        cold.tag64 = compute_clm_tag64(0, seq, 4);
        fill_clm_exact_tail(seq, 4, cold.exact_tail);
        cold.spec_tokens[0] = 25;
        cold.spec_tokens[1] = 26;
        cold.spec_len = 2;
        cold.spec_hits = 4;
        cold.spec_accepts = 0; // rejected in cold table
        cold.target_token = 777;
        cold.clm_fires = 20;
        cold.clm_successes = 20;
        cold.suffix_len = 4;
        cold.flags = static_cast<uint8_t>(kClmFlagSpec | kClmFlagResidual | kClmFlagVerifiedRecipe);
        check(ClmSidecar::write_cold_tier2_atomic(p.string(), {cold}, 1024, 0x55, &err),
              "write cold record for P1-2 merge test");

        ClmSidecar sidecar;
        check(sidecar.attach_cold_tier2(p.string(), &err), "attach cold record for P1-2 merge");

        // Record committed tokens -> inherits cold spec_hits=4, spec_accepts=0 so rejection sticks!
        sidecar.record_committed_tokens(seq, 6, 0);
        int32_t draft[6]{};
        int draft_len = 0;
        check(!sidecar.query_suffix_draft(seq, 4, 0, 6, draft, draft_len),
              "record_committed_tokens inherits Tier-2 spec_hits/spec_accepts instead of resetting to 0");

        // Now add a counterfactual fix on the same suffix where Tier-1 only had spec flags:
        // upsert a spec-only Tier-1 record first to exercise the exact existed && !Residual merge branch.
        ClmRecord spec_only{};
        spec_only.tag64 = cold.tag64;
        std::memcpy(spec_only.exact_tail, cold.exact_tail, sizeof(spec_only.exact_tail));
        spec_only.spec_tokens[0] = 25;
        spec_only.spec_tokens[1] = 26;
        spec_only.spec_len = 2;
        spec_only.target_token = -1;
        spec_only.suffix_len = 4;
        spec_only.flags = kClmFlagSpec;
        sidecar.upsert_record(spec_only);

        check(sidecar.record_counterfactual_fix(seq, 4, 0, 777, true, false, true, deny),
              "record_counterfactual_fix merges Tier-2 residual into Tier-1 spec-only slot");
        int32_t out_tok = -1;
        float out_delta = 0.0f;
        check(sidecar.query_logit_override(seq, 4, 0, false,
                                           [](int32_t) { return 0.1f; },
                                           deny, out_tok, out_delta) &&
                  out_tok == 777 && out_delta > 0.0f,
              "merged Tier-2 residual retains 20/20 evidence and fires immediately");
        sidecar.detach_cold_tier2();
        cleanup_file(p);
    }

    // P1-3: Strict vocab_size validation on load/attach and OOB clamping on query/record.
    {
        const auto mismatch_p = make_temp_path("p1_vocab_mismatch.clm");
        const auto oob_p = make_temp_path("p1_vocab_oob.clm");

        check(ClmSidecar::write_cold_tier2_atomic(mismatch_p.string(), {}, 2000, 0x1, &err),
              "write vocab=2000 empty file");

        ClmConfig cfg{};
        cfg.vocab_size = 1000;
        ClmSidecar sidecar(cfg);
        check(!sidecar.load_tier1(mismatch_p.string(), &err) && sidecar.vocab_size() == 1000,
              "load_tier1 rejects vocab mismatch without overwriting vocab_size_");
        check(!sidecar.attach_cold_tier2(mismatch_p.string(), &err) && sidecar.vocab_size() == 1000,
              "attach_cold_tier2 rejects vocab mismatch without overwriting vocab_size_");

        const int32_t ok_ctx[4] = {10, 20, 30, 40};
        const int32_t neg_ctx[4] = {10, -1, 30, 40};
        check(!sidecar.record_counterfactual_fix(ok_ctx, 4, 0, 1000, true, false, false, deny),
              "record_counterfactual_fix rejects target_token >= vocab_size_");
        check(!sidecar.record_counterfactual_fix(neg_ctx, 4, 0, 50, true, false, false, deny),
              "record_counterfactual_fix rejects negative suffix token");

        const int32_t oob_seq[6] = {1, 2, 3, 4, 1500, 5};
        sidecar.record_committed_tokens(oob_seq, 6, 0);
        int32_t draft[6]{};
        int draft_len = 0;
        check(!sidecar.query_suffix_draft(oob_seq, 4, 0, 6, draft, draft_len),
              "record_committed_tokens stops before OOB continuation token");

        // Cold file with vocab_size=0 header containing OOB spec_tokens & target_token.
        ClmRecord oob_spec{};
        const int32_t ctx_a[4] = {31, 32, 33, 34};
        oob_spec.tag64 = compute_clm_tag64(0, ctx_a, 4);
        fill_clm_exact_tail(ctx_a, 4, oob_spec.exact_tail);
        oob_spec.spec_tokens[0] = 5;
        oob_spec.spec_tokens[1] = 6;
        oob_spec.spec_tokens[2] = 1500;
        oob_spec.spec_tokens[3] = 7;
        oob_spec.spec_len = 4;
        oob_spec.suffix_len = 4;
        oob_spec.flags = kClmFlagSpec;

        ClmRecord oob_all{};
        const int32_t ctx_b[4] = {41, 42, 43, 44};
        oob_all.tag64 = compute_clm_tag64(0, ctx_b, 4);
        fill_clm_exact_tail(ctx_b, 4, oob_all.exact_tail);
        oob_all.spec_tokens[0] = 1500;
        oob_all.spec_len = 1;
        oob_all.target_token = 1500;
        oob_all.clm_fires = 20;
        oob_all.clm_successes = 20;
        oob_all.suffix_len = 4;
        oob_all.flags = static_cast<uint8_t>(kClmFlagSpec | kClmFlagResidual);

        check(ClmSidecar::write_cold_tier2_atomic(oob_p.string(), {oob_spec, oob_all}, 0, 0x2, &err),
              "write vocab=0 cold file with OOB tokens");
        check(sidecar.attach_cold_tier2(oob_p.string(), &err), "attach vocab=0 cold file");
        check(sidecar.query_suffix_draft(ctx_a, 4, 0, 6, draft, draft_len) &&
                  draft_len == 2 && draft[0] == 5 && draft[1] == 6,
              "query_suffix_draft truncates before first spec_token >= vocab_size_");
        check(!sidecar.query_suffix_draft(ctx_b, 4, 0, 6, draft, draft_len) && draft_len == 0,
              "query_suffix_draft returns false when first spec_token >= vocab_size_");
        int32_t out_tok = -1;
        float out_delta = 0.0f;
        check(!sidecar.query_logit_override(ctx_b, 4, 0, false,
                                            [](int32_t) { return 0.1f; },
                                            deny, out_tok, out_delta) &&
                  out_tok == -1 && out_delta == 0.0f,
              "query_logit_override rejects target_token >= vocab_size_");
        sidecar.detach_cold_tier2();
        cleanup_file(mismatch_p);
        cleanup_file(oob_p);
    }

    // Zero-record Tier-2 attach + header checksum corruption detection + math edge guards.
    {
        const auto empty_p = make_temp_path("p2_empty.clm");
        check(ClmSidecar::write_cold_tier2_atomic(empty_p.string(), {}, 512, 0x999, &err),
              "write zero-record Tier-2 .clm file");
        ClmSidecar sidecar;
        check(sidecar.attach_cold_tier2(empty_p.string(), &err) &&
                  sidecar.has_tier2() && sidecar.tier2_size() == 0,
              "zero-record Tier-2 .clm attaches cleanly");
        sidecar.detach_cold_tier2();

        // Corrupt vocab_size in header bytes [12..15] -> checksum MUST catch it!
        {
            std::fstream f(empty_p, std::ios::in | std::ios::out | std::ios::binary);
            uint32_t bad_vocab = 777;
            f.seekp(static_cast<std::streamoff>(offsetof(ClmHeader, vocab_size)));
            f.write(reinterpret_cast<const char*>(&bad_vocab), sizeof(bad_vocab));
        }
        check(!sidecar.load_tier1(empty_p.string(), &err),
              "load_tier1 detects corrupted header vocab_size via FNV-1a checksum");
        check(!sidecar.attach_cold_tier2(empty_p.string(), &err),
              "attach_cold_tier2 detects corrupted header vocab_size via FNV-1a checksum");
        cleanup_file(empty_p);

        check(std::fabs(wilson_lcb(5, 10, -2.0f) - 0.5f) < 1e-6f,
              "wilson_lcb clamps negative z to 0");
        check(compute_optimal_logit_delta(0.2f, 0.8f, std::numeric_limits<float>::infinity()) == 0.0f,
              "compute_optimal_logit_delta treats non-finite max_delta as 0.0f");
        check(compute_optimal_logit_delta(0.2f, 0.8f, std::numeric_limits<float>::quiet_NaN()) == 0.0f,
              "compute_optimal_logit_delta treats NaN max_delta as 0.0f");
    }

    // Bounded-RAM eviction at max_capacity preserves probe-chain reachability.
    {
        ClmConfig cfg{};
        cfg.initial_capacity = 64;
        cfg.max_capacity = 64;
        cfg.max_load_factor = 0.65f;
        ClmSidecar sidecar(cfg);

        // Insert 2 verified recipes sharing a forced tag64 cluster.
        const uint64_t cluster_tag = 0x4242424242424242ULL;
        const int32_t v0_ctx[4] = {10, 10, 10, 10};
        const int32_t v1_ctx[4] = {10, 10, 10, 11};
        auto insert_verified = [&](const int32_t ctx[4], int32_t tok) {
            ClmRecord r{};
            r.tag64 = cluster_tag;
            fill_clm_exact_tail(ctx, 4, r.exact_tail);
            r.target_token = tok;
            r.clm_fires = 20;
            r.clm_successes = 20;
            r.suffix_len = 4;
            r.flags = static_cast<uint8_t>(kClmFlagResidual | kClmFlagVerifiedRecipe);
            sidecar.upsert_record(r);
        };
        insert_verified(v0_ctx, 101);
        insert_verified(v1_ctx, 102);

        // Flood 80 non-verified records sharing the same home bucket to force eviction.
        for (int i = 0; i < 80; ++i) {
            ClmRecord r{};
            r.tag64 = cluster_tag;
            r.exact_tail[0] = 0;
            r.exact_tail[1] = 0;
            r.exact_tail[2] = 999;
            r.exact_tail[3] = static_cast<uint32_t>(i);
            r.spec_tokens[0] = static_cast<uint32_t>(i + 1);
            r.spec_len = 1;
            r.suffix_len = 4;
            r.flags = kClmFlagSpec;
            sidecar.upsert_record(r);
        }

        check(sidecar.tier1_capacity() == 64 && sidecar.tier1_size() <= 64,
              "eviction keeps Tier-1 strictly bounded at max_capacity=64");

        // Verify the two verified recipes were never evicted and probe chain is intact
        // by saving and inspecting the raw snapshot.
        const auto ev_p = make_temp_path("p2_eviction.clm");
        check(sidecar.save_tier1_atomic(ev_p.string(), &err), "save post-eviction snapshot");
        std::ifstream f(ev_p, std::ios::binary);
        ClmHeader hdr{};
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        bool found_v0 = false, found_v1 = false;
        for (uint64_t i = 0; i < hdr.num_records; ++i) {
            ClmRecord r{};
            f.read(reinterpret_cast<char*>(&r), sizeof(r));
            if (r.target_token == 101) found_v0 = true;
            if (r.target_token == 102) found_v1 = true;
        }
        f.close();
        check(found_v0 && found_v1,
              "verified high-value entries survive eviction flood intact");

        // Confirm live lookup reachability works after eviction by inserting & querying a new key.
        const int32_t post_seq[6] = {71, 72, 73, 74, 75, 76};
        sidecar.record_committed_tokens(post_seq, 6, 0);
        int32_t draft[6]{};
        int draft_len = 0;
        check(sidecar.query_suffix_draft(post_seq, 4, 0, 6, draft, draft_len) &&
                  draft_len == 2 && draft[0] == 75 && draft[1] == 76,
              "post-eviction probe chain remains intact for new insert + lookup");
        cleanup_file(ev_p);
    }
}

} // namespace

int main() {
    std::printf("== nemochonk clm sidecar ==\n");
    test_layout_and_sizes();
    test_hash_collision_rejection();
    test_phase_a_suffix_spec_and_backoff();
    test_phase_b_wilson_and_optimal_delta();
    test_persistence_and_two_tier();
    test_p1_halving_merge_vocab_and_hardening();

    // P2-12: first_target_idx skips prompt->prompt continuations while recording prompt->output boundary.
    {
        ClmConfig cfg;
        cfg.vocab_size = 1000;
        ClmSidecar sidecar(cfg);
        const int32_t seq[16] = {10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 26, 27};
        // First 8 tokens are prompt context; first generated token is index 8 (value 20).
        sidecar.record_committed_tokens(seq, 16, /*scope_id=*/0, /*first_target_idx=*/8);
        int32_t out_d[6] = {};
        int out_len = 0;
        // Pure prompt->prompt suffix [10,11,12,13] must NOT be recorded.
        check(!sidecar.query_suffix_draft(seq, 4, 0, 4, out_d, out_len, 0.0f),
              "P2-12: prompt->prompt continuation is not recorded");
        // Boundary suffix [14,15,16,17] -> [20,21,22,23] MUST be recorded.
        const int32_t bctx[4] = {14, 15, 16, 17};
        check(sidecar.query_suffix_draft(bctx, 4, 0, 4, out_d, out_len, 0.0f) &&
              out_len == 4 && out_d[0] == 20 && out_d[1] == 21,
              "P2-12: prompt->output boundary continuation is recorded");
    }

    std::printf("== nemochonk clm sidecar: %s (%d failed) ==\n",
                g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
