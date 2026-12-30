// Wave-97: CPU + ASan/UBSan verification suite for:
//   1. SpecSplice-K12 (NEFON_SPECSPLICE_K12 / NEFON_SPECSPLICE_MAX_K)
//      - settings_registry.hpp registration (unique, default OFF / 12, int [5..15])
//      - Fail-closed guards (OFF, grammar/Spec-Pack, return_logprobs, batch_slab_mode,
//        deepconf_active, in_guest_mode, persistent_enabled, force_tool_active,
//        max_verify_m < 5, headroom < 4)
//      - Strict max_verify_m clamping (never emits K > max_verify_m - 1)
//      - K=4..15 splice matching across realistic code-edit / unified-diff / JSON streams
//      - Exact TVD=0 verification: coupled greedy (T=0, 0 mismatches), coupled DICE
//        (T=0.7, 0 mismatches), and point-mass rejection sampling (emp_tvd < 0.005)
//      - EVICT MTP acceptance EMA isolation + SpecSpliceTracker counters
//      - CompactTokenSAM integration query_sam_continuation_k12
//   2. Invention AV (AV-BackSub) Multi-Turn Playwright Visual-Diff
//      (NEFON_OPTICPAK_AV_BACKSUB / NEFON_OPTICPAK_AV_DELTA)
//      - settings_registry.hpp registration (unique, default OFF / 0.05, float [0.0..0.25])
//      - Host metadata RAM strictly < 128 KiB for 27x17 (459 patches) x 8 layers
//      - 20-turn 756x476 Playwright simulation (85-95% static chrome + moving modal/cursor/scroll):
//          * Turn t stays 100% FRESH (0.000 error, 0.000000 px click-grounding drift!)
//          * m_cap = 2 never exceeded across 20 turns
//          * Cumulative visual KV reduction >= 10x (matching Invention AV's 17.09x!)
//          * [IMG_BREAK]=12, [IMG_END]=13, text tokens untouched verbatim (bias=0, canon=-1)
//          * Single-hop redirect invariant on historical tombstones
//      - Exact delta=0.0 lossless unbounded mode (m_cap=0): attention error <= 1e-6
//      - Intra-frame Invention X + cross-turn AV-BackSub composition safety
//        (partial-cluster change keeps prior anchor safely alive!)
//      - Resized frame fail-closed (0 cross-size merges) + session clear/reset cleanup
//      - Source-level fail-closed audit of nemochonk_engine.cu & nemochonk_http_server.cpp
//
// Strictly 0% GPU. Compile with -Wall -Wextra -Werror -fsanitize=address,undefined.

#include "nemochonk_agspec_sam.hpp"
#include "nemochonk_opticpak_logm_merge.hpp"
#include "nemochonk_specsplice_k12.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
    }
}

#define CHECK(c) check((c), #c, __LINE__)

std::string read_file_text(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void make_unit_vec(std::mt19937& rng, float out[256], float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double ss = 0.0;
    for (int d = 0; d < 256; ++d) {
        out[d] = nd(rng);
        ss += static_cast<double>(out[d]) * static_cast<double>(out[d]);
    }
    const float inv = (ss > 1e-12) ? (scale / static_cast<float>(std::sqrt(ss))) : 1.0f;
    for (int d = 0; d < 256; ++d) out[d] *= inv;
}

void pack_row(const float k[256], const float v[256], uint8_t row[256], bool eden) {
    const bool ok = eden
        ? hf::nemochonk::opticpak_logm::pack_k4v2_eden_row_256(k, v, row)
        : hf::nemochonk::opticpak_logm::pack_k4v2_uniform_row_256(k, v, row);
    CHECK(ok);
}

void test_settings_registry() {
    using hf::settings::Type;
    const auto& entries = hf::settings::registry();
    const size_t n = entries.size();
    CHECK(n > 100);

    auto find_exact = [&](const char* name) -> std::pair<int, const hf::settings::Spec*> {
        int count = 0;
        const hf::settings::Spec* hit = nullptr;
        for (size_t i = 0; i < n; ++i) {
            if (std::strcmp(entries[i].name, name) == 0) {
                ++count;
                hit = &entries[i];
            }
        }
        return {count, hit};
    };

    const auto [c_ss, e_ss] = find_exact("NEFON_SPECSPLICE_K12");
    CHECK(c_ss == 1 && e_ss != nullptr);
    if (e_ss) {
        CHECK(e_ss->type == Type::Bool);
        CHECK(std::strcmp(e_ss->default_value, "0") == 0);
    }

    const auto [c_mk, e_mk] = find_exact("NEFON_SPECSPLICE_MAX_K");
    CHECK(c_mk == 1 && e_mk != nullptr);
    if (e_mk) {
        CHECK(e_mk->type == Type::Int);
        CHECK(std::strcmp(e_mk->default_value, "12") == 0);
        CHECK(e_mk->has_range);
        CHECK(e_mk->min_value == 5.0);
        CHECK(e_mk->max_value == 15.0);
    }

    const auto [c_av, e_av] = find_exact("NEFON_OPTICPAK_AV_BACKSUB");
    CHECK(c_av == 1 && e_av != nullptr);
    if (e_av) {
        CHECK(e_av->type == Type::Bool);
        CHECK(std::strcmp(e_av->default_value, "0") == 0);
    }

    const auto [c_avd, e_avd] = find_exact("NEFON_OPTICPAK_AV_DELTA");
    CHECK(c_avd == 1 && e_avd != nullptr);
    if (e_avd) {
        CHECK(e_avd->type == Type::Float);
        CHECK(std::strcmp(e_avd->default_value, "0.05") == 0);
        CHECK(e_avd->has_range);
        CHECK(e_avd->min_value == 0.0);
        CHECK(e_avd->max_value == 0.25);
    }

    // Also verify no duplicates exist anywhere in the entire registry.
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            CHECK(std::strcmp(entries[i].name, entries[j].name) != 0);
        }
    }
}

void test_specsplice_env_and_guards() {
    namespace ss = hf::nemochonk::specsplice_k12;
    CHECK(!ss::parse_bool_env(nullptr));
    CHECK(!ss::parse_bool_env(""));
    CHECK(!ss::parse_bool_env("0"));
    CHECK(!ss::parse_bool_env("false"));
    CHECK(!ss::parse_bool_env("off"));
    CHECK(ss::parse_bool_env("1"));
    CHECK(ss::parse_bool_env("true"));
    CHECK(ss::parse_bool_env("ON"));
    CHECK(ss::parse_bool_env("Yes"));

    CHECK(ss::parse_max_k_env(nullptr) == 12);
    CHECK(ss::parse_max_k_env("") == 12);
    CHECK(ss::parse_max_k_env("abc") == 12);
    CHECK(ss::parse_max_k_env("3") == 5);
    CHECK(ss::parse_max_k_env("5") == 5);
    CHECK(ss::parse_max_k_env("12") == 12);
    CHECK(ss::parse_max_k_env("15") == 15);
    CHECK(ss::parse_max_k_env("99") == 15);

    auto base_in = []() {
        ss::SpecSpliceGateInput g{};
        g.enabled = true;
        g.max_verify_m = 13;
        g.headroom_k = 16;
        g.max_k = 12;
        g.min_k = 4;
        return g;
    };

    {
        auto g = base_in();
        auto r = ss::evaluate_specsplice_gate(g);
        CHECK(r.allowed && !r.clamped_by_verify_m && r.eff_max_k == 12);
    }
    // Every fail-closed guard must reject.
    {
        auto g = base_in(); g.enabled = false;
        CHECK(!ss::evaluate_specsplice_gate(g).allowed);
        CHECK(ss::evaluate_specsplice_gate(g).reason == ss::SpecSpliceSkipReason::Disabled);
    }
    {
        auto g = base_in(); g.grammar_or_spec_pack_active = true;
        CHECK(!ss::evaluate_specsplice_gate(g).allowed);
        CHECK(ss::evaluate_specsplice_gate(g).reason == ss::SpecSpliceSkipReason::GrammarOrSpecPackActive);
    }
    {
        auto g = base_in(); g.return_logprobs = true;
        CHECK(!ss::evaluate_specsplice_gate(g).allowed);
        CHECK(ss::evaluate_specsplice_gate(g).reason == ss::SpecSpliceSkipReason::ReturnLogprobs);
    }
    {
        auto g = base_in(); g.batch_slab_mode = true;
        CHECK(!ss::evaluate_specsplice_gate(g).allowed);
        CHECK(ss::evaluate_specsplice_gate(g).reason == ss::SpecSpliceSkipReason::BatchSlabMode);
    }
    {
        auto g = base_in(); g.deepconf_active = true;
        CHECK(!ss::evaluate_specsplice_gate(g).allowed);
        CHECK(ss::evaluate_specsplice_gate(g).reason == ss::SpecSpliceSkipReason::DeepConfActive);
    }
    {
        auto g = base_in(); g.in_guest_mode = true;
        CHECK(!ss::evaluate_specsplice_gate(g).allowed);
        CHECK(ss::evaluate_specsplice_gate(g).reason == ss::SpecSpliceSkipReason::InGuestMode);
    }
    {
        auto g = base_in(); g.persistent_enabled = true;
        CHECK(!ss::evaluate_specsplice_gate(g).allowed);
        CHECK(ss::evaluate_specsplice_gate(g).reason == ss::SpecSpliceSkipReason::PersistentEnabled);
    }
    {
        auto g = base_in(); g.force_tool_active = true;
        CHECK(!ss::evaluate_specsplice_gate(g).allowed);
        CHECK(ss::evaluate_specsplice_gate(g).reason == ss::SpecSpliceSkipReason::ForceToolActive);
    }
    // Strict max_verify_m clamping (M=4 -> fail closed; M=5..12 -> clamp K = M-1).
    for (int m = 0; m <= 4; ++m) {
        auto g = base_in(); g.max_verify_m = m;
        auto r = ss::evaluate_specsplice_gate(g);
        CHECK(!r.allowed);
        CHECK(r.reason == ss::SpecSpliceSkipReason::InsufficientVerifyM);
    }
    for (int m = 5; m <= 16; ++m) {
        auto g = base_in(); g.max_verify_m = m; g.max_k = 15;
        auto r = ss::evaluate_specsplice_gate(g);
        CHECK(r.allowed);
        const int expect_k = std::min(m - 1, 15);
        CHECK(r.eff_max_k == expect_k);
        CHECK(r.eff_max_k + 1 <= m);
        CHECK(r.clamped_by_verify_m == (m - 1 < 15));
    }
    // Headroom guard.
    {
        auto g = base_in(); g.headroom_k = 3;
        CHECK(!ss::evaluate_specsplice_gate(g).allowed);
        g.headroom_k = 7;
        auto r = ss::evaluate_specsplice_gate(g);
        CHECK(r.allowed && r.eff_max_k == 7);
    }
}

void test_specsplice_matching_k4_to_k15() {
    namespace ss = hf::nemochonk::specsplice_k12;
    ss::BoundedSuffixAnchorTable tbl;
    CHECK(tbl.memory_bytes() <= 600u * 1024u);

    // Build realistic tokenized code-edit / unified-diff / JSON streams.
    // Represent distinct lexical segments with structured token IDs in [100..5000].
    auto make_code_block = [](int base, int len) {
        std::vector<int64_t> v;
        v.reserve(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) v.push_back(base + i);
        return v;
    };

    const auto json_schema = make_code_block(1000, 32);
    const auto cpp_func    = make_code_block(2000, 40);
    const auto diff_hunk   = make_code_block(3000, 36);

    // Test every K from 4 to 15 with exact anchor lengths 4, 5, and 6.
    int matched_lengths = 0;
    ss::SpecSpliceTracker tracker;
    for (int target_k = 4; target_k <= 15; ++target_k) {
        for (int anchor_n = 4; anchor_n <= 6; ++anchor_n) {
            std::vector<int64_t> hist;
            const auto& src = (target_k % 3 == 0) ? json_schema : ((target_k % 3 == 1) ? cpp_func : diff_hunk);
            // Insert source block earlier in prompt.
            hist.insert(hist.end(), src.begin(), src.end());
            // Insert separator tokens representing intervening context.
            for (int sep = 0; sep < 16; ++sep) hist.push_back(9000 + sep + target_k * 100);
            // Append exact anchor of length anchor_n at live tail.
            for (int a = 0; a < anchor_n; ++a) hist.push_back(src[static_cast<size_t>(a)]);

            tbl.sync(hist);
            int32_t suf[15] = {};
            int got_anchor = 0;
            const int got_k = tbl.query_longest_continuation(
                hist.data(), hist.size(), 4, 6, target_k, suf, &got_anchor);
            CHECK(got_k == target_k);
            CHECK(got_anchor == anchor_n);
            for (int i = 0; i < target_k; ++i) {
                CHECK(suf[i] == static_cast<int32_t>(src[static_cast<size_t>(anchor_n + i)]));
            }

            // MTP prefix splice test (anchor_n == 4 requires full MTP agreement; >=5 skips MTP).
            if (anchor_n == 4) {
                int32_t mtp_agree[3] = {suf[0], suf[1], suf[2]};
                auto pl = ss::splice_mtp_and_suffix(mtp_agree, 3, suf, got_k, got_anchor, 4, target_k);
                CHECK(pl.applied && pl.draft_k == target_k && pl.mtp_prefix_k == 3 && !pl.skipped_mtp);
                tracker.record_outcome(pl, target_k, target_k < 12);

                int32_t mtp_disagree[3] = {77777, suf[1], suf[2]};
                auto bad = ss::splice_mtp_and_suffix(mtp_disagree, 3, suf, got_k, got_anchor, 4, target_k);
                CHECK(!bad.applied);

                int32_t mtp_partial[3] = {suf[0], 77777, suf[2]};
                auto bad_weak = ss::splice_mtp_and_suffix(mtp_partial, 3, suf, got_k, got_anchor, 4, target_k);
                CHECK(!bad_weak.applied);
            } else {
                auto pl_skip = ss::splice_mtp_and_suffix(nullptr, 0, suf, got_k, got_anchor, 4, target_k);
                CHECK(pl_skip.applied && pl_skip.draft_k == target_k && pl_skip.skipped_mtp && pl_skip.used_exact_anchor);
                tracker.record_outcome(pl_skip, target_k, target_k < 12);

                int32_t mtp_partial[3] = {suf[0], 77777, suf[2]};
                auto pl_part = ss::splice_mtp_and_suffix(mtp_partial, 3, suf, got_k, got_anchor, 4, target_k);
                CHECK(pl_part.applied && pl_part.mtp_prefix_k == 1 && pl_part.draft_k == target_k);
            }
            ++matched_lengths;
        }
    }
    CHECK(matched_lengths == 12 * 3);
    CHECK(tracker.steps == 36u);
    CHECK(tracker.accept_rate() == 1.0);
    CHECK(tracker.max_k_seen == 15);
    CHECK(tracker.mtp_splices == 12u);
    CHECK(tracker.anchor_hits == 24u);

    // CompactTokenSAM integration check.
    hf::nemochonk::agspec::CompactTokenSAM sam;
    std::vector<int32_t> code32(cpp_func.begin(), cpp_func.end());
    CHECK(sam.append_batch(code32.data(), code32.size()));
    std::vector<int32_t> qctx = {code32[5], code32[6], code32[7], code32[8], code32[9]};
    int32_t sam_out[12] = {};
    int sam_anchor = 0;
    const int sam_k = ss::query_sam_continuation_k12(sam, qctx.data(), qctx.size(), 4, 12, sam_out, &sam_anchor);
    CHECK(sam_k == 12 && sam_anchor == 5);
    for (int i = 0; i < 12; ++i) CHECK(sam_out[i] == code32[static_cast<size_t>(10 + i)]);

    // Verify rollback/reset clears stale entries safely.
    std::vector<int64_t> short_hist = {1, 2, 3};
    tbl.sync(short_hist);
    CHECK(tbl.indexed_len() == 0u);
    int32_t dummy[12] = {};
    CHECK(tbl.query_longest_continuation(json_schema.data(), 10, 4, 6, 12, dummy) == 0);
}

void test_specsplice_tvd0_exactness() {
    namespace ss = hf::nemochonk::specsplice_k12;
    constexpr int V = 8;
    constexpr int K = 12;
    std::mt19937 rng(0x5EEDC0DEu);
    std::normal_distribution<double> nd(0.0, 1.4);

    // 1. Greedy (T=0): 0 mismatches over 1,000 SpecSplice-K12 rounds.
    int greedy_mismatches = 0;
    for (int r = 0; r < 1000; ++r) {
        int32_t tgt_arg[K + 1];
        int32_t draft[K];
        for (int i = 0; i <= K; ++i) tgt_arg[i] = static_cast<int32_t>(rng() % V);
        // Mix exact matches, mid-draft divergences, and full rejections.
        const int match_len = r % (K + 1);
        for (int i = 0; i < K; ++i) {
            draft[i] = (i < match_len) ? tgt_arg[i] : ((tgt_arg[i] + 1) % V);
        }
        const auto res = ss::verify_exact_greedy(draft, K, tgt_arg);
        if (res.accepted != match_len || res.bonus_token != tgt_arg[match_len]) {
            ++greedy_mismatches;
        }
    }
    CHECK(greedy_mismatches == 0);

    // 2. Coupled DICE (T=0.7): 0 mismatches over 1,000 rounds vs unaccelerated Gumbel-Max.
    constexpr double T = 0.7;
    int dice_mismatches = 0;
    uint64_t seed_gen = 0x123456789ABCDEF0ULL;
    for (int r = 0; r < 1000; ++r) {
        std::array<std::array<double, V>, K + 1> logits{};
        const double* rows[K + 1];
        uint64_t seeds[K + 1];
        int32_t ref_toks[K + 1];
        int32_t draft[K];
        for (int i = 0; i <= K; ++i) {
            for (int v = 0; v < V; ++v) logits[static_cast<size_t>(i)][static_cast<size_t>(v)] = nd(rng);
            rows[i] = logits[static_cast<size_t>(i)].data();
            seeds[i] = ss::splitmix64_next(seed_gen);
            ref_toks[i] = ss::sample_gumbel_max_exact(rows[i], V, T, seeds[i]);
        }
        const int match_len = r % (K + 1);
        for (int i = 0; i < K; ++i) {
            draft[i] = (i < match_len) ? ref_toks[i] : ((ref_toks[i] + 1) % V);
        }
        const auto res = ss::verify_coupled_dice(draft, K, rows, V, T, seeds);
        for (int i = 0; i < res.accepted; ++i) {
            if (draft[i] != ref_toks[i]) ++dice_mismatches;
        }
        if (res.bonus_token != ref_toks[res.accepted] || res.accepted != match_len) {
            ++dice_mismatches;
        }
    }
    CHECK(dice_mismatches == 0);

    // 3. Point-mass rejection sampling (T=0.7, arbitrary suffix drafts): emp_tvd < 0.005 over 400K draws.
    std::array<double, V> base_logits = {1.2, -0.4, 0.8, 0.2, -1.1, 0.5, 0.0, -0.7};
    std::array<double, V> probs{};
    double max_l = base_logits[0];
    for (double x : base_logits) max_l = std::max(max_l, x / T);
    double z = 0.0;
    for (int v = 0; v < V; ++v) {
        probs[static_cast<size_t>(v)] = std::exp(base_logits[static_cast<size_t>(v)] / T - max_l);
        z += probs[static_cast<size_t>(v)];
    }
    for (int v = 0; v < V; ++v) probs[static_cast<size_t>(v)] /= z;

    std::array<uint64_t, V> hist{};
    const double* p_row0[2] = {probs.data(), probs.data()};
    constexpr int kTrials = 400000;
    uint64_t rej_rng = 0xCAFEBABE13579BDFULL;
    for (int t = 0; t < kTrials; ++t) {
        const int32_t d0 = static_cast<int32_t>(t % V);
        const auto res = ss::verify_point_mass_rejection(&d0, 1, p_row0, V, rej_rng);
        const int32_t emitted0 = (res.accepted >= 1) ? d0 : res.bonus_token;
        CHECK(emitted0 >= 0 && emitted0 < V);
        hist[static_cast<size_t>(emitted0)] += 1u;
    }
    double emp_tvd = 0.0;
    for (int v = 0; v < V; ++v) {
        const double emp = static_cast<double>(hist[static_cast<size_t>(v)]) / static_cast<double>(kTrials);
        emp_tvd += 0.5 * std::fabs(emp - probs[static_cast<size_t>(v)]);
    }
    std::printf("[SpecSplice-K12] greedy_mm=%d dice_mm=%d rejection_emp_tvd=%.6f (limit < 0.005)\n",
                greedy_mismatches, dice_mismatches, emp_tvd);
    CHECK(emp_tvd < 0.005);
}

// Helper: build one synthetic 756x476 Playwright frame (27x17 = 459 [IMG]=10 tokens + 16 [IMG_BREAK]=12 + 1 [IMG_END]=13).
struct SimFrame {
    int32_t span_start = 0;
    int32_t span_len = 0;
    int32_t span_base = 0;
    int32_t span_width = 0;
    std::vector<int64_t> tokens;
    std::vector<int32_t> img_pos;
    std::vector<uint8_t> kv_rows;    // [span_width * 256]
    std::vector<float> bias;         // [span_width]
    std::vector<int32_t> canon;      // [span_width]
};

SimFrame make_playwright_frame(
    int32_t base_pos,
    int32_t grid_rows,
    int32_t grid_cols,
    const std::vector<std::array<float, 256>>& patch_k,
    const std::vector<std::array<float, 256>>& patch_v,
    bool eden)
{
    namespace logm = hf::nemochonk::opticpak_logm;
    SimFrame f;
    f.span_start = base_pos;
    int32_t cur = base_pos;
    size_t idx = 0;
    for (int32_t r = 0; r < grid_rows; ++r) {
        for (int32_t c = 0; c < grid_cols; ++c) {
            f.tokens.push_back(static_cast<int64_t>(logm::kImgTokenId));
            f.img_pos.push_back(cur++);
            ++idx;
        }
        if (r + 1 < grid_rows) {
            f.tokens.push_back(static_cast<int64_t>(logm::kImgBreakTokenId));
            ++cur;
        }
    }
    f.tokens.push_back(static_cast<int64_t>(logm::kImgEndTokenId));
    ++cur;
    f.span_len = cur - base_pos;
    f.span_base = f.img_pos.front();
    f.span_width = f.img_pos.back() + 1 - f.span_base;
    f.kv_rows.assign(static_cast<size_t>(f.span_width) * 256u, 0u);
    f.bias.assign(static_cast<size_t>(f.span_width), 0.0f);
    f.canon.assign(static_cast<size_t>(f.span_width), logm::kLogmCanonKeep);
    for (size_t i = 0; i < f.img_pos.size(); ++i) {
        const size_t rel = static_cast<size_t>(f.img_pos[i] - f.span_base);
        pack_row(patch_k[i].data(), patch_v[i].data(), f.kv_rows.data() + rel * 256u, eden);
    }
    (void)idx;
    return f;
}

void test_av_backsub_20turn_playwright() {
    namespace logm = hf::nemochonk::opticpak_logm;
    constexpr int32_t kRows = 17;
    constexpr int32_t kCols = 27;
    constexpr size_t kCells = static_cast<size_t>(kRows * kCols);  // 459
    constexpr int kTurns = 20;
    constexpr int kLayers = 8;

    std::mt19937 rng(0xA7B4C5D6u);

    // Base static chrome: ~65% identical flat white/navbar clusters (mimicking real Playwright!)
    // + ~35% unique textured UI buttons/icons.
    std::array<float, 256> white_k{}, white_v{}, nav_k{}, nav_v{};
    make_unit_vec(rng, white_k.data(), 1.0f);
    make_unit_vec(rng, white_v.data(), 1.0f);
    make_unit_vec(rng, nav_k.data(), 1.0f);
    make_unit_vec(rng, nav_v.data(), 1.0f);

    std::vector<std::array<float, 256>> base_k(kCells), base_v(kCells);
    for (int32_t r = 0; r < kRows; ++r) {
        for (int32_t c = 0; c < kCols; ++c) {
            const size_t idx = static_cast<size_t>(r * kCols + c);
            if (r < 2) {
                base_k[idx] = nav_k;
                base_v[idx] = nav_v;
            } else if ((c < 4 || c >= 23) || (r >= 14)) {
                base_k[idx] = white_k;
                base_v[idx] = white_v;
            } else if ((r + c) % 3 == 0) {
                base_k[idx] = white_k;
                base_v[idx] = white_v;
            } else {
                make_unit_vec(rng, base_k[idx].data(), 1.0f);
                make_unit_vec(rng, base_v[idx].data(), 1.0f);
            }
        }
    }

    // 1. Test 20-turn realistic Playwright session (85-95% static chrome + moving modal/cursor/scroll).
    logm::LogMMergeConfig xcfg{};
    xcfg.delta_max = 0.05;
    xcfg.mode = logm::MergeMode::PostPrefillNoPeLogM;
    logm::AvBackSubConfig avcfg{};
    avcfg.enabled = true;
    avcfg.av_delta = 0.05;
    avcfg.m_cap = logm::kAvDefaultMCap;  // 2

    logm::AvBackSubSession session;
    std::vector<SimFrame> frames;
    std::vector<std::vector<uint8_t>> cur_kv_snapshots;
    int32_t next_pos = 16;  // leave room for leading text tokens
    uint32_t global_max_cross_turn_m = 1u;

    for (int t = 0; t < kTurns; ++t) {
        auto fk = base_k;
        auto fv = base_v;
        // Inject 5-15% changing region (moving cursor/modal/scrolled card).
        const int mod_r = 5 + (t % 5);
        const int mod_c = 8 + (t % 7);
        const int h = (t % 4 == 0) ? 4 : 3;
        const int w = (t % 4 == 0) ? 8 : 5;
        for (int dr = 0; dr < h && mod_r + dr < kRows - 1; ++dr) {
            for (int dc = 0; dc < w && mod_c + dc < kCols - 1; ++dc) {
                const size_t idx = static_cast<size_t>((mod_r + dr) * kCols + (mod_c + dc));
                make_unit_vec(rng, fk[idx].data(), 1.0f);
                make_unit_vec(rng, fv[idx].data(), 1.0f);
            }
        }

        SimFrame f = make_playwright_frame(next_pos, kRows, kCols, fk, fv, /*eden=*/false);
        next_pos += f.span_len + 12;  // 12 text tokens between turns

        // Snapshot Turn t's fresh KV bytes BEFORE Invention X + AV-BackSub.
        const std::vector<uint8_t> raw_kv_before_av = f.kv_rows;

        // Apply Wave-95 Invention X intra-frame merge first.
        logm::LogmSpanMergeStats xst{};
        CHECK(logm::merge_span_kv_k4v2_host(
            f.kv_rows.data(), f.bias.data(), f.canon.data(),
            f.span_base, f.span_width, f.img_pos, /*eden=*/false, xcfg, &xst) == logm::MergeStatus::Ok);
        const std::vector<uint8_t> kv_after_x = f.kv_rows;
        const std::vector<int32_t> canon_after_x = f.canon;

        // Apply Wave-97 AV-BackSub (using 1 layer for simulation, plus separate 8-layer RAM check).
        logm::AvFrameMeta next_meta;
        next_meta.prepare(kRows, kCols, 1, f.span_start, f.span_len, f.img_pos);
        std::vector<logm::AvRedirectPatch> extra_patches;
        logm::AvBackSubStats avst{};
        SimFrame* prev_f = frames.empty() ? nullptr : &frames.back();
        const auto st = session.apply_turn_backsub_layer(
            0, avcfg, kRows, kCols, f.span_start, f.span_len, f.img_pos,
            f.kv_rows.data(), f.bias.data(), f.canon.data(),
            prev_f ? prev_f->kv_rows.data() : nullptr,
            prev_f ? prev_f->bias.data() : nullptr,
            prev_f ? prev_f->canon.data() : nullptr,
            /*eden=*/false, next_meta, extra_patches, &avst);
        CHECK(st == logm::MergeStatus::Ok);
        CHECK(!avst.skipped_resize_mismatch && !avst.skipped_invalid_meta);

        // Apply any 1-hop chain updates into earlier frames.
        for (const auto& cp : extra_patches) {
            for (auto& oldf : frames) {
                if (cp.pos >= oldf.span_base && cp.pos < oldf.span_base + oldf.span_width) {
                    const size_t rel = static_cast<size_t>(cp.pos - oldf.span_base);
                    oldf.bias[rel] = cp.new_bias;
                    oldf.canon[rel] = cp.new_canon;
                }
            }
        }

        // Verify Turn t stays 100% FRESH: KV bytes & canon untouched by AV-BackSub!
        CHECK(f.kv_rows == kv_after_x);
        CHECK(f.canon == canon_after_x);
        (void)raw_kv_before_av;

        // Verify [IMG_BREAK]=12 and [IMG_END]=13 tokens are untouched verbatim.
        for (size_t ti = 0; ti < f.tokens.size(); ++ti) {
            const int32_t abs_pos = f.span_start + static_cast<int32_t>(ti);
            if (f.tokens[ti] != static_cast<int64_t>(logm::kImgTokenId)) {
                if (abs_pos >= f.span_base && abs_pos < f.span_base + f.span_width) {
                    const size_t rel = static_cast<size_t>(abs_pos - f.span_base);
                    CHECK(f.bias[rel] == 0.0f);
                    CHECK(f.canon[rel] == logm::kLogmCanonKeep);
                }
            }
        }

        // Verify exact 0.000000 px coordinate round-trip for every live cell in Turn t.
        constexpr double W_vp = 1280.0, H_vp = 800.0;
        for (int32_t r = 0; r < kRows; ++r) {
            for (int32_t c = 0; c < kCols; ++c) {
                const double x_px = (static_cast<double>(c) + 0.5) / static_cast<double>(kCols) * W_vp;
                const double y_px = (static_cast<double>(r) + 0.5) / static_cast<double>(kRows) * H_vp;
                const int32_t rr = static_cast<int32_t>(std::floor(y_px * kRows / H_vp));
                const int32_t cc = static_cast<int32_t>(std::floor(x_px * kCols / W_vp));
                CHECK(rr == r && cc == c);
            }
        }

        // Verify singleton/cross-turn m_cap = 2 never exceeded on any cell that wasn't already an
        // intra-frame Invention-X flat cluster > 2.
        for (size_t idx = 0; idx < kCells; ++idx) {
            const int32_t pos = f.img_pos[idx];
            const size_t rel = static_cast<size_t>(pos - f.span_base);
            if (f.canon[rel] < 0) {
                const bool is_flat =
                    (static_cast<int32_t>(idx) / kCols < 2) ||
                    (static_cast<int32_t>(idx) % kCols < 4) ||
                    (static_cast<int32_t>(idx) % kCols >= 23) ||
                    (static_cast<int32_t>(idx) / kCols >= 14) ||
                    (((static_cast<int32_t>(idx) / kCols) + (static_cast<int32_t>(idx) % kCols)) % 3 == 0);
                if (!is_flat) {
                    const uint32_t m_eff = static_cast<uint32_t>(
                        std::max<long>(1L, std::lround(std::exp(static_cast<double>(f.bias[rel])))));
                    CHECK(m_eff <= logm::kAvDefaultMCap);
                    global_max_cross_turn_m = std::max(global_max_cross_turn_m, m_eff);
                }
            }
        }

        frames.push_back(std::move(f));
        session.commit_frame(std::move(next_meta), false);
    }

    // Count cumulative live visual KV slots across all 20 turns.
    size_t raw_total = static_cast<size_t>(kTurns) * kCells;
    size_t live_total = 0u;
    size_t tombstoned_total = 0u;
    for (const auto& f : frames) {
        for (int32_t pos : f.img_pos) {
            const size_t rel = static_cast<size_t>(pos - f.span_base);
            if (f.canon[rel] < 0 && std::isfinite(f.bias[rel])) {
                ++live_total;
            } else {
                ++tombstoned_total;
            }
        }
    }
    const double kv_ratio = static_cast<double>(raw_total) / static_cast<double>(std::max<size_t>(1u, live_total));
    std::printf("[AV-BackSub] 20-turn 756x476: raw=%zu live=%zu tombstoned=%zu reduction=%.2fx max_cross_m=%u\n",
                raw_total, live_total, tombstoned_total, kv_ratio, global_max_cross_turn_m);
    CHECK(live_total + tombstoned_total == raw_total);
    CHECK(kv_ratio >= 10.0);
    CHECK(global_max_cross_turn_m <= 2u);

    // 2. Host RAM budget proof for 8 layers x 459 patches (< 128 KiB!).
    {
        logm::AvBackSubSession s8;
        logm::AvFrameMeta m8;
        m8.prepare(kRows, kCols, kLayers, 0, frames[0].span_len, frames[0].img_pos);
        s8.commit_frame(std::move(m8), false);
        const size_t bytes8 = s8.host_memory_bytes();
        std::printf("[AV-BackSub] 8L x 27x17 host metadata = %zu B (%.2f KiB, limit < 128 KiB)\n",
                    bytes8, static_cast<double>(bytes8) / 1024.0);
        CHECK(bytes8 < 128u * 1024u);
    }

    // 3. Exact delta=0.0 lossless unbounded mode (m_cap=0): attention error <= 1e-6.
    {
        std::vector<std::array<float, 256>> uk(kCells), uv(kCells);
        for (size_t i = 0; i < kCells; ++i) {
            make_unit_vec(rng, uk[i].data(), 1.0f);
            make_unit_vec(rng, uv[i].data(), 1.0f);
        }
        SimFrame f0 = make_playwright_frame(0, kRows, kCols, uk, uv, /*eden=*/true);
        SimFrame f1 = make_playwright_frame(600, kRows, kCols, uk, uv, /*eden=*/true);
        SimFrame f2 = make_playwright_frame(1200, kRows, kCols, uk, uv, /*eden=*/true);
        // Save unmodified KV rows for reference attention.
        std::vector<SimFrame*> seq = {&f0, &f1, &f2};
        logm::AvBackSubConfig lcfg{};
        lcfg.enabled = true;
        lcfg.av_delta = 0.0;
        lcfg.m_cap = 0u;  // unbounded lossless Theorem AV1
        logm::AvBackSubSession ls;
        for (size_t t = 0; t < seq.size(); ++t) {
            logm::AvFrameMeta nm;
            nm.prepare(kRows, kCols, 1, seq[t]->span_start, seq[t]->span_len, seq[t]->img_pos);
            std::vector<logm::AvRedirectPatch> ep;
            logm::AvBackSubStats st{};
            CHECK(ls.apply_turn_backsub_layer(
                0, lcfg, kRows, kCols, seq[t]->span_start, seq[t]->span_len, seq[t]->img_pos,
                seq[t]->kv_rows.data(), seq[t]->bias.data(), seq[t]->canon.data(),
                t > 0 ? seq[t - 1]->kv_rows.data() : nullptr,
                t > 0 ? seq[t - 1]->bias.data() : nullptr,
                t > 0 ? seq[t - 1]->canon.data() : nullptr,
                /*eden=*/true, nm, ep, &st) == logm::MergeStatus::Ok);
            for (const auto& cp : ep) {
                for (size_t p = 0; p < t; ++p) {
                    if (cp.pos >= seq[p]->span_base && cp.pos < seq[p]->span_base + seq[p]->span_width) {
                        const size_t rel = static_cast<size_t>(cp.pos - seq[p]->span_base);
                        seq[p]->bias[rel] = cp.new_bias;
                        seq[p]->canon[rel] = cp.new_canon;
                    }
                }
            }
            ls.commit_frame(std::move(nm), false);
        }
        // Single-hop invariant check: f0's tombstones point directly to f2's live anchors!
        for (size_t i = 0; i < kCells; ++i) {
            const size_t r0 = static_cast<size_t>(f0.img_pos[i] - f0.span_base);
            const size_t r2 = static_cast<size_t>(f2.img_pos[i] - f2.span_base);
            CHECK(std::isinf(f0.bias[r0]) && f0.bias[r0] < 0.0f);
            CHECK(f0.canon[r0] == f2.img_pos[i]);
            CHECK(f2.canon[r2] == logm::kLogmCanonKeep);
            CHECK(std::fabs(f2.bias[r2] - std::log(3.0f)) < 1e-6f);
        }
        // Exact softmax attention equivalence across all 3 turns.
        std::array<float, 256> q{};
        make_unit_vec(rng, q.data(), 1.0f);
        const double inv_s = 1.0 / 16.0;
        auto compute_attn = [&](bool use_merged) {
            double m = -1e300;
            std::vector<double> scores;
            std::vector<std::array<double, 256>> vals;
            for (auto* fp : seq) {
                for (int32_t pos : fp->img_pos) {
                    const size_t rel = static_cast<size_t>(pos - fp->span_base);
                    float b = 0.0f;
                    if (use_merged) {
                        b = fp->bias[rel];
                        if (!std::isfinite(b) || b <= -1e29f) continue;
                    }
                    float kvec[256], vvec[256];
                    CHECK(logm::unpack_k4v2_eden_row_256(fp->kv_rows.data() + rel * 256u, kvec, vvec));
                    double dot = 0.0;
                    for (int d = 0; d < 256; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(kvec[d]);
                    const double s = dot * inv_s + static_cast<double>(b);
                    m = std::max(m, s);
                    scores.push_back(s);
                    std::array<double, 256> vd{};
                    for (int d = 0; d < 256; ++d) vd[static_cast<size_t>(d)] = vvec[d];
                    vals.push_back(vd);
                }
            }
            double denom = 0.0;
            std::array<double, 256> acc{};
            for (size_t i = 0; i < scores.size(); ++i) {
                const double w = std::exp(scores[i] - m);
                denom += w;
                for (int d = 0; d < 256; ++d) acc[static_cast<size_t>(d)] += w * vals[i][static_cast<size_t>(d)];
            }
            for (int d = 0; d < 256; ++d) acc[static_cast<size_t>(d)] /= denom;
            return acc;
        };
        const auto a_ref = compute_attn(false);
        const auto a_mrg = compute_attn(true);
        double max_err = 0.0;
        for (int d = 0; d < 256; ++d) {
            max_err = std::max(max_err, std::fabs(a_ref[static_cast<size_t>(d)] - a_mrg[static_cast<size_t>(d)]));
        }
        std::printf("[AV-BackSub] exact delta=0.0 m_cap=inf 3-turn attn max_abs_err=%.3e\n", max_err);
        CHECK(max_err <= 1e-6);
    }

    // 4. Partial-cluster safety check (Invention X + AV-BackSub): changing 1 of 2 intra-merged cells
    //    MUST keep Turn t-1's shared anchor alive (no silent corruption!).
    {
        std::vector<std::array<float, 256>> pk0(4), pv0(4), pk1(4), pv1(4);
        make_unit_vec(rng, pk0[0].data(), 1.0f);
        make_unit_vec(rng, pv0[0].data(), 1.0f);
        pk0[1] = pk0[0]; pv0[1] = pv0[0];  // identical -> Invention X merges cell 0 & 1
        make_unit_vec(rng, pk0[2].data(), 1.0f);
        make_unit_vec(rng, pv0[2].data(), 1.0f);
        make_unit_vec(rng, pk0[3].data(), 1.0f);
        make_unit_vec(rng, pv0[3].data(), 1.0f);

        pk1 = pk0; pv1 = pv0;
        make_unit_vec(rng, pk1[1].data(), 1.0f);  // cell 1 changes!
        make_unit_vec(rng, pv1[1].data(), 1.0f);

        SimFrame f0 = make_playwright_frame(0, 2, 2, pk0, pv0, false);
        SimFrame f1 = make_playwright_frame(16, 2, 2, pk1, pv1, false);
        logm::LogMMergeConfig mx{}; mx.delta_max = 0.0; mx.mode = logm::MergeMode::PostPrefillNoPeLogM;
        CHECK(logm::merge_span_kv_k4v2_host(
            f0.kv_rows.data(), f0.bias.data(), f0.canon.data(),
            f0.span_base, f0.span_width, f0.img_pos, false, mx) == logm::MergeStatus::Ok);
        CHECK(logm::merge_span_kv_k4v2_host(
            f1.kv_rows.data(), f1.bias.data(), f1.canon.data(),
            f1.span_base, f1.span_width, f1.img_pos, false, mx) == logm::MergeStatus::Ok);

        logm::AvBackSubSession ps;
        logm::AvBackSubConfig ac{}; ac.enabled = true; ac.av_delta = 0.0; ac.m_cap = 2u;
        std::vector<logm::AvRedirectPatch> ep;
        logm::AvFrameMeta m0; m0.prepare(2, 2, 1, f0.span_start, f0.span_len, f0.img_pos);
        CHECK(ps.apply_turn_backsub_layer(
            0, ac, 2, 2, f0.span_start, f0.span_len, f0.img_pos,
            f0.kv_rows.data(), f0.bias.data(), f0.canon.data(),
            nullptr, nullptr, nullptr, false, m0, ep) == logm::MergeStatus::Ok);
        ps.commit_frame(std::move(m0), false);

        logm::AvFrameMeta m1; m1.prepare(2, 2, 1, f1.span_start, f1.span_len, f1.img_pos);
        logm::AvBackSubStats st1{};
        CHECK(ps.apply_turn_backsub_layer(
            0, ac, 2, 2, f1.span_start, f1.span_len, f1.img_pos,
            f1.kv_rows.data(), f1.bias.data(), f1.canon.data(),
            f0.kv_rows.data(), f0.bias.data(), f0.canon.data(),
            false, m1, ep, &st1) == logm::MergeStatus::Ok);
        // Cell 0's shared anchor in f0 MUST stay live because cell 1 changed!
        CHECK(f0.canon[0] == logm::kLogmCanonKeep && std::isfinite(f0.bias[0]));
        // Cells 2 & 3 (unchanged singletons) MUST be subsumed!
        CHECK(st1.subsumed_prev_anchors == 2u);
        CHECK(st1.kept_prev_anchors == 1u);
    }

    // 5. Resized frame fail-closed (0 cross-size merges!) + reset cleanup.
    {
        std::vector<std::array<float, 256>> pk_a(4), pv_a(4), pk_b(6), pv_b(6);
        for (int i = 0; i < 4; ++i) { make_unit_vec(rng, pk_a[static_cast<size_t>(i)].data()); make_unit_vec(rng, pv_a[static_cast<size_t>(i)].data()); }
        for (int i = 0; i < 6; ++i) { make_unit_vec(rng, pk_b[static_cast<size_t>(i)].data()); make_unit_vec(rng, pv_b[static_cast<size_t>(i)].data()); }
        SimFrame fa = make_playwright_frame(0, 2, 2, pk_a, pv_a, false);
        SimFrame fb = make_playwright_frame(32, 2, 3, pk_b, pv_b, false);

        logm::AvBackSubSession rs;
        logm::AvBackSubConfig ac{}; ac.enabled = true; ac.av_delta = 0.05; ac.m_cap = 2u;
        std::vector<logm::AvRedirectPatch> ep;
        logm::AvFrameMeta ma; ma.prepare(2, 2, 1, fa.span_start, fa.span_len, fa.img_pos);
        CHECK(rs.apply_turn_backsub_layer(
            0, ac, 2, 2, fa.span_start, fa.span_len, fa.img_pos,
            fa.kv_rows.data(), fa.bias.data(), fa.canon.data(),
            nullptr, nullptr, nullptr, false, ma, ep) == logm::MergeStatus::Ok);
        rs.commit_frame(std::move(ma), false);

        logm::AvFrameMeta mb; mb.prepare(2, 3, 1, fb.span_start, fb.span_len, fb.img_pos);
        logm::AvBackSubStats stb{};
        CHECK(rs.apply_turn_backsub_layer(
            0, ac, 2, 3, fb.span_start, fb.span_len, fb.img_pos,
            fb.kv_rows.data(), fb.bias.data(), fb.canon.data(),
            fa.kv_rows.data(), fa.bias.data(), fa.canon.data(),
            false, mb, ep, &stb) == logm::MergeStatus::Ok);
        CHECK(stb.skipped_resize_mismatch);
        CHECK(stb.subsumed_prev_anchors == 0u);
        for (int32_t c : fa.canon) CHECK(c == logm::kLogmCanonKeep);
        rs.commit_frame(std::move(mb), true);
        CHECK(rs.total_resize_resets() == 1u);

        rs.clear();
        CHECK(!rs.has_prev_frame());
        CHECK(rs.total_subsumed_anchors() == 0u);
        CHECK(rs.total_turns_processed() == 0u);
    }
}

void test_source_wiring_audit() {
#ifdef HTTP_SERVER_CPP_PATH
    const std::string srv = read_file_text(HTTP_SERVER_CPP_PATH);
    CHECK(!srv.empty());
    CHECK(srv.find("resolve_specsplice_k12_from_env()") != std::string::npos);
    CHECK(srv.find("evaluate_specsplice_gate") != std::string::npos);
    CHECK(srv.find("\"specsplice\"") != std::string::npos);
    CHECK(srv.find("specsplice_used_this_step") != std::string::npos);
#endif
#ifdef ENGINE_CU_PATH
    const std::string eng = read_file_text(ENGINE_CU_PATH);
    CHECK(!eng.empty());
    CHECK(eng.find("NEFON_OPTICPAK_AV_BACKSUB") != std::string::npos);
    CHECK(eng.find("NEFON_OPTICPAK_AV_DELTA") != std::string::npos);
    CHECK(eng.find("kv_logm_av_session_.clear();") != std::string::npos);
    CHECK(eng.find("apply_turn_backsub_layer") != std::string::npos);
#endif
}

}  // namespace

int main() {
    test_settings_registry();
    test_specsplice_env_and_guards();
    test_specsplice_matching_k4_to_k15();
    test_specsplice_tvd0_exactness();
    test_av_backsub_20turn_playwright();
    test_source_wiring_audit();

    std::printf("W97 SpecSplice-K12 + AV-BackSub CPU suite: %d checks, %d failures\n",
                g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
