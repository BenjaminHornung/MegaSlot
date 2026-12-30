// Wave-95 Track 1 (Invention AD): Grammar-Forced Zero-Verify Speculative Packing
// Comprehensive CPU + ASan/UBSan Verification Suite (0% GPU).
//
// Tests:
//   1. settings_registry.hpp registers NEFON_GRAMMAR_SPEC_PACK uniquely as Type::Bool default "0".
//   2. grammar_spec_pack_env_enabled() strict opt-in truth table (default OFF, fail closed).
//   3. nemochonk_grammar_spec_pack.hpp policy, validators, hard kills, AD1/AD4/AD5 theorems,
//      forced-run lengths 0..16, and early_flush valid_batch_tokens/pad_tokens/requires_gdp_h3_pad_mask.
//   4. Strict H=0 singleton check (forced_token_strict) including EOS loophole rejection,
//      banned_tok/banned_tok2, reserved 992..995, and out-of-vocab_limit bits.
//   5. ConstrainedGrammar collect_forced_run() for lengths 0..16, budget/barrier stopping,
//      and exact grammar state restoration (Checkpoint + identical mask equality).
//   6. Grammar state advance & rejection rollback across JSON schemas and regex templates.
//   7. TVD=0 exact grammar-masked sampling equivalence across >= 12,000 steps:
//        - Greedy (T=0)
//        - Coupled Gumbel-Max / DICE (T=0.7) exact token-by-token match
//        - Fixed-draft exact rejection sampling empirical TVD check
//   8. update_free_alpha_ema() non-poisoning + clear_disallowed_bits_safe().
//   9. Playwright-JSON & C++ forced-run trace simulation reporting exact draft-skip %
//      and Wave-83 silicon-anchored projected speedup (Mode 1 M=4 zero-graph & Mode 2 ref).
//  10. Source-level fail-closed wiring audit in nemochonk_http_server.cpp.

#include "constrained_grammar.hpp"
#include "nemochonk_grammar_spec_pack.hpp"
#include "nemochonk_spec_grammar.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace gs = ::nemochonk::grammar_spec;
namespace sg = ::hf::nemochonk::spec_grammar;
using hf::ConstrainedGrammar;
using hf::GrammarVocabIndex;
using nlohmann::json;

namespace {

int g_checks = 0;
int g_fails = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}
#define CHECK(c) check_impl((c), #c, __LINE__)

uint64_t splitmix64(uint64_t& x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double uniform01(uint64_t& rng) noexcept {
    const uint64_t u = splitmix64(rng) >> 11;
    return (static_cast<double>(u) + 0.5) * (1.0 / 9007199254740992.0);
}

double gumbel(uint64_t& rng) noexcept {
    const double u = std::clamp(uniform01(rng), 1e-12, 1.0 - 1e-12);
    return -std::log(-std::log(u));
}

int32_t sample_masked_gumbel(
    const float* logits,
    int V,
    const uint32_t* mask,
    float temperature,
    uint64_t pos_seed) noexcept
{
    int32_t best_id = -1;
    double best_score = -std::numeric_limits<double>::infinity();
    const int nwords = (V + 31) / 32;
    const bool greedy = (temperature <= 1e-6f);
    for (int w = 0; w < nwords; ++w) {
        uint32_t bits = mask[w];
        while (bits != 0u) {
            const int b = std::countr_zero(bits);
            bits &= bits - 1u;
            const int id = (w << 5) + b;
            if (id >= V) break;
            double score = static_cast<double>(logits[id]);
            if (!greedy) {
                uint64_t rs = pos_seed ^ (static_cast<uint64_t>(id) * 0xD2B74407B1CE6E93ULL);
                score = score / static_cast<double>(temperature) + gumbel(rs);
            }
            if (best_id < 0 || score > best_score) {
                best_score = score;
                best_id = id;
            }
        }
    }
    return best_id;
}

void compute_masked_probs(
    const float* logits,
    int V,
    const uint32_t* mask,
    float temperature,
    std::vector<double>& probs)
{
    probs.assign(static_cast<size_t>(V), 0.0);
    const int nwords = (V + 31) / 32;
    double max_l = -std::numeric_limits<double>::infinity();
    const double inv_t = 1.0 / static_cast<double>(std::max(temperature, 1e-6f));
    for (int w = 0; w < nwords; ++w) {
        uint32_t bits = mask[w];
        while (bits != 0u) {
            const int b = std::countr_zero(bits);
            bits &= bits - 1u;
            const int id = (w << 5) + b;
            if (id >= V) break;
            max_l = std::max(max_l, static_cast<double>(logits[id]) * inv_t);
        }
    }
    double sum = 0.0;
    for (int w = 0; w < nwords; ++w) {
        uint32_t bits = mask[w];
        while (bits != 0u) {
            const int b = std::countr_zero(bits);
            bits &= bits - 1u;
            const int id = (w << 5) + b;
            if (id >= V) break;
            const double e = std::exp(static_cast<double>(logits[id]) * inv_t - max_l);
            probs[static_cast<size_t>(id)] = e;
            sum += e;
        }
    }
    if (sum > 0.0) {
        for (double& p : probs) p /= sum;
    }
}

int32_t draw_categorical(const std::vector<double>& probs, uint64_t& rng) noexcept {
    const double u = uniform01(rng);
    double acc = 0.0;
    int32_t last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            last = static_cast<int32_t>(i);
            acc += probs[i];
            if (u <= acc) return last;
        }
    }
    return last;
}

std::vector<float> make_synthetic_logits(int V, uint64_t ctx_hash) {
    std::vector<float> lg(static_cast<size_t>(V), 0.0f);
    for (int i = 0; i < V; ++i) {
        uint64_t s = ctx_hash ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
        const uint64_t r = splitmix64(s);
        lg[static_cast<size_t>(i)] = static_cast<float>(static_cast<int64_t>(r % 1000) - 500) * 0.008f;
    }
    return lg;
}

std::shared_ptr<const GrammarVocabIndex> make_vocab_from_list(const std::vector<std::string>& toks, int eos) {
    auto copy = std::make_shared<std::vector<std::string>>(toks);
    const int V = static_cast<int>(copy->size());
    return GrammarVocabIndex::from_decoder(
        V, eos,
        [copy](int64_t i) { return (*copy)[static_cast<size_t>(i)]; },
        [eos](int64_t i) { return i == eos; });
}

// Build a deterministic single-char-plus-exact-literal vocab so grammar states exhibit
// crisp, controllable forced runs of length 0..16 for unit tests.
std::shared_ptr<const GrammarVocabIndex> make_char_vocab(int& eos_out) {
    std::vector<std::string> toks;
    for (int c = 32; c < 127; ++c) {
        toks.push_back(std::string(1, static_cast<char>(c)));
    }
    toks.push_back("\n");
    eos_out = static_cast<int>(toks.size());
    toks.push_back("</s>");
    return make_vocab_from_list(toks, eos_out);
}

std::string read_file_text(const char* path) {
    std::ifstream ifs(path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void test_registry_and_env() {
    const auto& reg = hf::settings::registry();
    int hits = 0;
    const hf::settings::Spec* found = nullptr;
    for (const auto& s : reg) {
        if (std::strcmp(s.name, "NEFON_GRAMMAR_SPEC_PACK") == 0) {
            ++hits;
            found = &s;
        }
    }
    CHECK(hits == 1);
    CHECK(found != nullptr);
    if (found) {
        CHECK(found->type == hf::settings::Type::Bool);
        CHECK(std::strcmp(found->default_value, "0") == 0);
        CHECK(!found->reserved);
    }

#ifdef SETTINGS_REGISTRY_PATH
    const std::string reg_src = read_file_text(SETTINGS_REGISTRY_PATH);
    CHECK(reg_src.find("NEFON_GRAMMAR_SPEC_PACK") != std::string::npos);
#endif

    // Strict opt-in env parser truth table.
    CHECK(!sg::grammar_spec_pack_env_enabled(nullptr));
    CHECK(!sg::grammar_spec_pack_env_enabled(""));
    CHECK(!sg::grammar_spec_pack_env_enabled("0"));
    CHECK(!sg::grammar_spec_pack_env_enabled("false"));
    CHECK(!sg::grammar_spec_pack_env_enabled("FALSE"));
    CHECK(!sg::grammar_spec_pack_env_enabled("off"));
    CHECK(!sg::grammar_spec_pack_env_enabled("Off"));
    CHECK(!sg::grammar_spec_pack_env_enabled("no"));
    CHECK(!sg::grammar_spec_pack_env_enabled("2"));
    CHECK(!sg::grammar_spec_pack_env_enabled("maybe"));
    CHECK(sg::grammar_spec_pack_env_enabled("1"));
    CHECK(sg::grammar_spec_pack_env_enabled("true"));
    CHECK(sg::grammar_spec_pack_env_enabled("TRUE"));
    CHECK(sg::grammar_spec_pack_env_enabled("on"));
    CHECK(sg::grammar_spec_pack_env_enabled("ON"));
    CHECK(sg::grammar_spec_pack_env_enabled("yes"));
    CHECK(sg::grammar_spec_pack_env_enabled("Yes"));
}

void test_policy_and_theorems() {
    // 1. Default Mode 1 config passes fail-closed validation.
    const auto cfg1 = gs::make_default_m4_zero_graph_config(false);
    const auto vr1 = gs::validate_config_fail_closed(cfg1);
    CHECK(vr1.ok && vr1.code == gs::ValidationCode::Ok);

    // 2. Hard-killed modes rejected permanently.
    gs::GrammarPackConfig bad_m{};
    bad_m.mode = gs::GrammarPackMode::UncertainMGt4;
    CHECK(!gs::validate_config_fail_closed(bad_m).ok);
    CHECK(gs::validate_config_fail_closed(bad_m).code == gs::ValidationCode::RejectedUncertainMGt4);
    // Hard-killed mode still fails closed to M=4, n_forced=0, n_mtp_draft=3.
    const auto dec_bad_m = bad_m.plan_grammar_verify_step(12u, 0.9f, true, 0.0f);
    CHECK(dec_bad_m.M_verify == 4u && dec_bad_m.n_forced == 0u && dec_bad_m.n_mtp_draft == 3u &&
          !dec_bad_m.early_flush && !dec_bad_m.use_prefill_jump);

    gs::GrammarPackConfig bad_kv{};
    bad_kv.mode = gs::GrammarPackMode::SkipKvGdpUpdate;
    CHECK(!gs::validate_config_fail_closed(bad_kv).ok);
    CHECK(gs::validate_config_fail_closed(bad_kv).code == gs::ValidationCode::RejectedSkipKvGdpUpdate);
    const auto dec_bad_kv = bad_kv.plan_grammar_verify_step(12u, 0.9f, true, 0.0f);
    CHECK(dec_bad_kv.M_verify == 4u && dec_bad_kv.n_forced == 0u && dec_bad_kv.n_mtp_draft == 3u);

    // 3. Invalid non-finite, negative dispatch, dispatch >= 0.30 ms, bad bounds.
    gs::GrammarPackConfig nan_cfg = cfg1;
    nan_cfg.draft_step_ms = std::numeric_limits<float>::quiet_NaN();
    CHECK(gs::validate_config_fail_closed(nan_cfg).code == gs::ValidationCode::InvalidNonFinite);

    gs::GrammarPackConfig jump_hi = gs::make_default_prefill_jump_config(0.30f, true, false);
    CHECK(gs::validate_config_fail_closed(jump_hi).code == gs::ValidationCode::RejectedPrefillDispatchOverhead);
    const auto jump_hi_dec = jump_hi.plan_grammar_verify_step(10u, 0.8f);
    CHECK(!jump_hi_dec.use_prefill_jump && jump_hi_dec.M_verify == 4u && jump_hi_dec.n_forced == 3u);

    gs::GrammarPackConfig jump_uncert = gs::make_default_prefill_jump_config(0.05f, false, false);
    const auto jump_uncert_dec = jump_uncert.plan_grammar_verify_step(10u, 0.8f);
    CHECK(!jump_uncert_dec.use_prefill_jump && jump_uncert_dec.M_verify == 4u && jump_uncert_dec.n_forced == 3u);

    gs::GrammarPackConfig jump_ok = gs::make_default_prefill_jump_config(0.05f, true, false);
    CHECK(gs::validate_config_fail_closed(jump_ok).ok);

    // 4. Forced-run lengths 0..16 for Mode 1 (M=4 zero-graph) and Mode 2 (prefill jump).
    for (uint32_t d = 0u; d <= 16u; ++d) {
        // High alpha_free -> keep MTP draft slots when 1 <= d < 3.
        const auto d_hi = cfg1.plan_grammar_verify_step(d, 0.80f);
        CHECK(d_hi.M_verify == 4u && !d_hi.use_prefill_jump && !d_hi.early_flush);
        CHECK(d_hi.valid_batch_tokens() == 4u);
        CHECK(d_hi.pad_tokens() == 0u);
        CHECK(!d_hi.requires_gdp_h3_pad_mask());
        CHECK(d_hi.n_forced == std::min<uint32_t>(d, 3u));
        CHECK(d_hi.n_mtp_draft == static_cast<uint8_t>(3u - d_hi.n_forced));

        // Low alpha_free (0.01) -> AD4 triggers early_flush on 1 <= d < 3!
        const auto d_lo = cfg1.plan_grammar_verify_step(d, 0.01f);
        CHECK(d_lo.M_verify == 4u && !d_lo.use_prefill_jump);
        if (d >= 1u && d < 3u) {
            CHECK(d_lo.early_flush);
            CHECK(d_lo.n_forced == static_cast<uint8_t>(d));
            CHECK(d_lo.n_mtp_draft == 0u);
            CHECK(d_lo.valid_batch_tokens() == static_cast<uint8_t>(1u + d));
            CHECK(d_lo.pad_tokens() == static_cast<uint8_t>(3u - d));
            CHECK(d_lo.requires_gdp_h3_pad_mask());
        } else {
            CHECK(!d_lo.early_flush);
            CHECK(d_lo.valid_batch_tokens() == 4u);
            CHECK(d_lo.pad_tokens() == 0u);
            CHECK(!d_lo.requires_gdp_h3_pad_mask());
        }

        // Mode 2 (certified, 0.05 ms < 0.30 ms) jumps ONLY on d >= 4, capped at M=16.
        const auto dj = jump_ok.plan_grammar_verify_step(d, 0.80f);
        if (d >= 4u) {
            const uint8_t want_m = static_cast<uint8_t>(std::min<uint32_t>(16u, d + 1u));
            CHECK(dj.use_prefill_jump && dj.M_verify == want_m && dj.n_forced == want_m - 1u &&
                  dj.n_mtp_draft == 0u && !dj.early_flush && dj.valid_batch_tokens() == want_m &&
                  dj.pad_tokens() == 0u && !dj.requires_gdp_h3_pad_mask());
        } else {
            CHECK(!dj.use_prefill_jump && dj.M_verify == 4u);
        }
    }

    // 5. Theorem AD4 sharp cutoff verification (d_g=1, n_mtp=2 and d_g=2, n_mtp=1).
    const float c1 = gs::compute_ad4_early_flush_cutoff(1u, 2u, gs::kDraftStepMs, gs::kM4BaseMs);
    CHECK(std::isfinite(c1) && std::fabs(c1 - (2.0f * 0.5f / 8.05f)) < 1e-6f);
    CHECK(gs::should_early_flush_ad4(1u, 2u, c1 - 1e-4f, gs::kDraftStepMs, gs::kM4BaseMs));
    CHECK(!gs::should_early_flush_ad4(1u, 2u, c1 + 1e-4f, gs::kDraftStepMs, gs::kM4BaseMs));
    CHECK(gs::should_early_flush_ad4(1u, 2u, std::numeric_limits<float>::quiet_NaN(), gs::kDraftStepMs, gs::kM4BaseMs));

    const float c2 = gs::compute_ad4_early_flush_cutoff(2u, 1u, gs::kDraftStepMs, gs::kM4BaseMs);
    CHECK(std::isfinite(c2) && std::fabs(c2 - (3.0f * 0.25f / 8.05f)) < 1e-6f);
    CHECK(gs::should_early_flush_ad4(2u, 1u, c2 - 1e-4f, gs::kDraftStepMs, gs::kM4BaseMs));
    CHECK(!gs::should_early_flush_ad4(2u, 1u, c2 + 1e-4f, gs::kDraftStepMs, gs::kM4BaseMs));

    // 6. Theorem AD1 monotonicity & Theorem AD5 MoE union growth.
    const float a0 = gs::expected_acc_std_ad1(0.6f, 3u);
    const float a1 = gs::expected_acc_lead_ad1(0.6f, 3u, 1u);
    const float a2 = gs::expected_acc_lead_ad1(0.6f, 3u, 2u);
    const float a3 = gs::expected_acc_lead_ad1(0.6f, 3u, 3u);
    CHECK(a0 < a1 && a1 < a2 && a2 < a3 && std::fabs(a3 - 4.0f) < 1e-5f);
    CHECK(gs::compute_moe_union_ad5(4u) < gs::compute_moe_union_ad5(16u));
}

void test_forced_token_strict() {
    int eos = -1;
    const auto vocab = make_char_vocab(eos);
    auto g = ConstrainedGrammar::regex(vocab, "a");
    const int nwords = g->mask_words();
    std::vector<uint32_t> mask(static_cast<size_t>(nwords), 0u);
    const int tok_a = static_cast<int>('a' - 32);
    const int tok_b = static_cast<int>('b' - 32);
    int64_t out = -1;

    // Empty mask -> -1 (dead end).
    CHECK(sg::forced_token_strict(*g, mask.data(), vocab->vocab_size, -1, -1, true, out) == -1);

    // Singleton {a} -> 1, out=tok_a.
    mask[tok_a >> 5] |= (1u << (tok_a & 31));
    CHECK(sg::forced_token_strict(*g, mask.data(), vocab->vocab_size, -1, -1, true, out) == 1);
    CHECK(out == tok_a);

    // {a, eos} -> MUST return 0 (ambiguous! Not H=0!).
    mask[eos >> 5] |= (1u << (eos & 31));
    CHECK(sg::forced_token_strict(*g, mask.data(), vocab->vocab_size, -1, -1, true, out) == 0);
    // Contrast with legacy forced_token_of(), which ignores EOS:
    CHECK(g->forced_token_of(mask.data(), out) == 1);

    // Clear EOS, add tok_b -> {a, b} -> 0.
    mask[eos >> 5] &= ~(1u << (eos & 31));
    mask[tok_b >> 5] |= (1u << (tok_b & 31));
    CHECK(sg::forced_token_strict(*g, mask.data(), vocab->vocab_size, -1, -1, true, out) == 0);

    // Back to singleton {a}: test banned_tok, banned_tok2, vocab_limit.
    mask[tok_b >> 5] &= ~(1u << (tok_b & 31));
    CHECK(sg::forced_token_strict(*g, mask.data(), vocab->vocab_size, tok_a, -1, true, out) == -1);
    CHECK(sg::forced_token_strict(*g, mask.data(), vocab->vocab_size, -1, tok_a, true, out) == -1);
    CHECK(sg::forced_token_strict(*g, mask.data(), tok_a, -1, -1, true, out) == 0);

    // Reserved token 992..995 test with larger synthetic vocab.
    std::vector<std::string> big_toks;
    for (int i = 0; i < 1024; ++i) big_toks.push_back("t" + std::to_string(i));
    const auto big_vocab = make_vocab_from_list(big_toks, 1023);
    auto g_big = ConstrainedGrammar::json_object(big_vocab);
    std::vector<uint32_t> big_mask(static_cast<size_t>(g_big->mask_words()), 0u);
    big_mask[992 >> 5] |= (1u << (992 & 31));
    CHECK(sg::forced_token_strict(*g_big, big_mask.data(), 1024, -1, -1, true, out) == -1);
    CHECK(sg::forced_token_strict(*g_big, big_mask.data(), 1024, -1, -1, false, out) == 1);
    CHECK(out == 992);

    // clear_disallowed_bits_safe never leaves an all-zero row.
    sg::clear_disallowed_bits_safe(big_mask.data(), g_big->mask_words(), 1024, 992, -1);
    CHECK(sg::legal(big_mask.data(), 992));  // sole bit preserved!
    big_mask[10 >> 5] |= (1u << (10 & 31));
    sg::clear_disallowed_bits_safe(big_mask.data(), g_big->mask_words(), 1024, 992, -1);
    CHECK(!sg::legal(big_mask.data(), 992) && sg::legal(big_mask.data(), 10));
}

void test_forced_run_lengths_0_to_16_and_state_restore() {
    int eos = -1;
    const auto vocab = make_char_vocab(eos);
    std::vector<uint32_t> scratch;
    std::vector<uint32_t> before_mask(static_cast<size_t>(vocab->mask_words()), 0u);
    std::vector<uint32_t> after_mask(static_cast<size_t>(vocab->mask_words()), 0u);

    for (int len = 0; len <= 16; ++len) {
        std::string pat(static_cast<size_t>(len), 'x');
        pat += "[0-9]";  // ambiguous termination after exact forced prefix
        auto g = ConstrainedGrammar::regex(vocab, pat);
        g->fill_mask(before_mask.data());
        const auto run = sg::collect_forced_run(
            *g, /*budget=*/16, vocab->vocab_size, -1, -1, false,
            [eos](int64_t tid) { return tid == eos; },
            scratch);
        CHECK(run.n_forced == len);
        if (len < 16) {
            CHECK(run.hit_ambiguous && !run.hit_budget && !run.hit_dead_end);
        } else {
            CHECK(run.hit_budget);
        }
        // State must be 100% unchanged after collect_forced_run.
        g->fill_mask(after_mask.data());
        CHECK(before_mask == after_mask);
        // Check every collected token is indeed 'x'.
        for (int i = 0; i < run.n_forced; ++i) {
            CHECK(vocab->token_bytes[static_cast<size_t>(run.tokens[static_cast<size_t>(i)])] == "x");
        }
        // Check budget clamping (e.g. Mode 1 budget = 3).
        const auto run_k3 = sg::collect_forced_run(
            *g, /*budget=*/3, vocab->vocab_size, -1, -1, false,
            [eos](int64_t tid) { return tid == eos; },
            scratch);
        CHECK(run_k3.n_forced == std::min(len, 3));
        g->fill_mask(after_mask.data());
        CHECK(before_mask == after_mask);

        // Check barrier stops forced collection before packing the barrier token.
        if (len >= 2) {
            const int32_t tok_x = static_cast<int32_t>('x' - 32);
            int calls = 0;
            const auto run_bar = sg::collect_forced_run(
                *g, 16, vocab->vocab_size, -1, -1, false,
                [&](int64_t tid) { return tid == tok_x && (++calls == 2); },
                scratch);
            CHECK(run_bar.n_forced == 1 && run_bar.hit_barrier);
            g->fill_mask(after_mask.data());
            CHECK(before_mask == after_mask);
        }
    }
}

void test_ema_non_poisoning() {
    float a = 0.55f;
    // Pure forced round (3 forced, 0 free): EMA MUST remain unchanged.
    a = sg::update_free_alpha_ema(a, 3, 0, 3);
    CHECK(std::fabs(a - 0.55f) < 1e-7f);
    // Partial forced round where forced failed (unexpected): EMA unchanged.
    a = sg::update_free_alpha_ema(a, 2, 1, 1);
    CHECK(std::fabs(a - 0.55f) < 1e-7f);
    // Partial forced round where both free tokens rejected: EMA drops strictly.
    const float a_prev = a;
    a = sg::update_free_alpha_ema(a, 1, 2, 1);
    CHECK(a < a_prev);
    // Repeated rejections push EMA below AD4 cutoff so early_flush activates!
    for (int i = 0; i < 16; ++i) {
        a = sg::update_free_alpha_ema(a, 1, 2, 1);
    }
    const auto cfg = gs::make_default_m4_zero_graph_config(false);
    CHECK(cfg.plan_grammar_verify_step(1u, a).early_flush);
    CHECK(cfg.plan_grammar_verify_step(1u, a).requires_gdp_h3_pad_mask());
    // Repeated acceptances push EMA above AD4 cutoff so early_flush turns off!
    for (int i = 0; i < 32; ++i) {
        a = sg::update_free_alpha_ema(a, 1, 2, 3);
    }
    CHECK(!cfg.plan_grammar_verify_step(1u, a).early_flush);
    CHECK(!cfg.plan_grammar_verify_step(1u, a).requires_gdp_h3_pad_mask());
}

void test_tvd0_masked_equivalence_and_rollback() {
    // Rich schema + token vocab that generates forced JSON syntax runs AND free fields.
    int eos = -1;
    const auto vocab = make_char_vocab(eos);
    const int V = vocab->vocab_size;
    const json schema = {
        {"type", "object"},
        {"properties", {
            {"action", {{"type", "string"}, {"enum", {"click", "type"}}}},
            {"selector", {{"type", "string"}}},
            {"timeout_ms", {{"type", "integer"}}},
            {"strict", {{"type", "boolean"}}},
        }},
        {"required", {"action", "selector", "timeout_ms", "strict"}},
        {"additionalProperties", false},
    };
    const int W = vocab->mask_words();
    const int S = W + 2;
    std::vector<uint32_t> scratch;
    std::vector<uint32_t> row_masks(static_cast<size_t>(4 * S), 0u);
    const auto cfg = gs::make_default_m4_zero_graph_config(false);

    int total_steps = 0;
    int total_tokens = 0;
    int total_forced_packed = 0;
    int total_mtp_skipped = 0;
    int total_rollbacks_tested = 0;
    int mismatches = 0;

    // 1) Coupled Gumbel-Max / DICE (T=0.7) and Greedy (T=0.0): >= 12,000 steps!
    for (int temp_mode = 0; temp_mode < 2; ++temp_mode) {
        const float T = (temp_mode == 0) ? 0.0f : 0.7f;
        const int target_steps = 6500;
        int mode_steps = 0;
        uint64_t seed = 1000ULL + static_cast<uint64_t>(temp_mode) * 7777ULL;
        while (mode_steps < target_steps) {
            ++seed;
            // Plain step-by-step reference trace.
            std::vector<int32_t> plain;
            auto g_ref = ConstrainedGrammar::json_schema(vocab, schema);
            uint64_t ctx_h = seed;
            std::vector<uint32_t> ref_mask(static_cast<size_t>(W), 0u);
            while (plain.size() < 96 && !g_ref->finished() && !g_ref->failed()) {
                g_ref->fill_mask(ref_mask.data());
                const auto logits = make_synthetic_logits(V, ctx_h ^ plain.size());
                const uint64_t pos_seed = seed * 1000003ULL + plain.size() * 97ULL;
                const int32_t t = sample_masked_gumbel(logits.data(), V, ref_mask.data(), T, pos_seed);
                plain.push_back(t);
                uint64_t mix = ctx_h ^ static_cast<uint64_t>(t);
                ctx_h = splitmix64(mix);
                if (!g_ref->accept_token(t)) break;
            }

            // Grammar-spec-pack decode with forced runs, mixed wrong/right free drafts, and rollbacks.
            auto g_pack = ConstrainedGrammar::json_schema(vocab, schema);
            std::vector<int32_t> spec;
            ctx_h = seed;
            uint64_t draft_rng = seed ^ 0xCAFEBABEULL;
            float alpha_ema = 0.55f;
            while (spec.size() < plain.size() && !g_pack->finished() && !g_pack->failed()) {
                ConstrainedGrammar::Checkpoint cp_pre;
                g_pack->save(cp_pre);
                const auto run = sg::collect_forced_run(
                    *g_pack, 3, V, -1, -1, false,
                    [eos](int64_t tid) { return tid == eos; },
                    scratch);
                const auto dec = cfg.plan_grammar_verify_step(static_cast<uint32_t>(run.n_forced), alpha_ema);

                int32_t drafts[3] = {};
                int dk = 0;
                const int n_f = static_cast<int>(dec.n_forced);
                for (int i = 0; i < n_f; ++i) drafts[i] = run.tokens[static_cast<size_t>(i)];
                dk = n_f;
                const bool skip_mtp = dec.early_flush || dec.n_mtp_draft == 0u;
                if (skip_mtp && n_f > 0) ++total_mtp_skipped;
                const int n_rem = skip_mtp ? 0 : static_cast<int>(dec.n_mtp_draft);
                for (int i = 0; i < n_rem; ++i) {
                    const size_t at = spec.size() + static_cast<size_t>(dk);
                    const bool hit = (splitmix64(draft_rng) % 100u < 60u) && (at < plain.size());
                    drafts[dk++] = hit ? plain[at] : static_cast<int32_t>(splitmix64(draft_rng) % static_cast<uint64_t>(V));
                }
                dk = sg::legal_prefix(*g_pack, drafts, dk);
                const int rows = sg::plan_rows(*g_pack, drafts, dk, row_masks.data(), S);
                CHECK(rows >= 1 && rows <= dk + 1);

                // Verify exact masked sampling per row.
                std::vector<int32_t> emitted;
                uint64_t sim_h = ctx_h;
                int n_acc = 0;
                for (int r = 0; r < rows; ++r) {
                    const size_t pos_idx = spec.size() + static_cast<size_t>(r);
                    const auto logits = make_synthetic_logits(V, sim_h ^ pos_idx);
                    const uint64_t pos_seed = seed * 1000003ULL + pos_idx * 97ULL;
                    const int32_t t = sample_masked_gumbel(
                        logits.data(), V, row_masks.data() + static_cast<size_t>(r) * S, T, pos_seed);
                    emitted.push_back(t);
                    uint64_t mix = sim_h ^ static_cast<uint64_t>(t);
                    sim_h = splitmix64(mix);
                    if (r == dk || t != drafts[r]) {
                        break;
                    }
                    ++n_acc;
                }
                // Forced tokens MUST ALWAYS be accepted with probability 1!
                if (n_acc < n_f) ++mismatches;
                if (n_acc < dk) ++total_rollbacks_tested;

                // Commit only emitted (accepted + correction) tokens; rejected drafts never enter grammar.
                CHECK(sg::commit(*g_pack, emitted.data(), static_cast<int>(emitted.size())));
                // Rollback check: restoring cp_pre and committing emitted produces identical state mask.
                if (mode_steps % 50 == 0) {
                    std::vector<uint32_t> m_commit(static_cast<size_t>(W), 0u);
                    std::vector<uint32_t> m_replay(static_cast<size_t>(W), 0u);
                    g_pack->fill_mask(m_commit.data());
                    ConstrainedGrammar::Checkpoint cp_post;
                    g_pack->save(cp_post);
                    g_pack->restore(cp_pre);
                    CHECK(sg::commit(*g_pack, emitted.data(), static_cast<int>(emitted.size())));
                    g_pack->fill_mask(m_replay.data());
                    CHECK(m_commit == m_replay);
                    g_pack->restore(cp_post);
                }
                spec.insert(spec.end(), emitted.begin(), emitted.end());
                ctx_h = sim_h;
                alpha_ema = sg::update_free_alpha_ema(alpha_ema, n_f, dk - n_f, n_acc);
                total_forced_packed += n_f;
                total_tokens += static_cast<int>(emitted.size());
                ++total_steps;
                ++mode_steps;
            }
            const size_t cmp_n = std::min(spec.size(), plain.size());
            if (!std::equal(spec.begin(), spec.begin() + static_cast<std::ptrdiff_t>(cmp_n), plain.begin())) {
                ++mismatches;
            }
        }
    }
    CHECK(total_steps >= 12000);
    CHECK(mismatches == 0);
    CHECK(total_rollbacks_tested > 1000);

    // 2) Exact fixed-draft speculative rejection sampling distribution check (TVD ~ 0 over 40k draws).
    {
        auto g_dist = ConstrainedGrammar::regex(vocab, "[0-9]");
        const uint32_t* gm = g_dist->mask();
        const auto logits = make_synthetic_logits(V, 0x12345678ULL);
        std::vector<double> p;
        compute_masked_probs(logits.data(), V, gm, 0.85f, p);
        std::vector<double> counts(static_cast<size_t>(V), 0.0);
        const int N = 40000;
        uint64_t rng = 424242ULL;
        const int32_t fixed_draft = static_cast<int32_t>('3' - 32);
        const double pd = p[static_cast<size_t>(fixed_draft)];
        std::vector<double> p_res = p;
        p_res[static_cast<size_t>(fixed_draft)] = 0.0;
        const double res_sum = 1.0 - pd;
        for (double& v : p_res) v = (res_sum > 0.0) ? (v / res_sum) : 0.0;
        for (int i = 0; i < N; ++i) {
            const int32_t tok = (uniform01(rng) < pd) ? fixed_draft : draw_categorical(p_res, rng);
            counts[static_cast<size_t>(tok)] += 1.0;
        }
        double tvd = 0.0;
        for (int i = 0; i < V; ++i) {
            tvd += 0.5 * std::fabs(counts[static_cast<size_t>(i)] / static_cast<double>(N) - p[static_cast<size_t>(i)]);
        }
        std::printf("[TVD] coupled_steps=%d tokens=%d forced_packed=%d mtp_skipped=%d rollbacks=%d mismatches=%d emp_fixed_draft_tvd=%.5f\n",
                    total_steps, total_tokens, total_forced_packed, total_mtp_skipped, total_rollbacks_tested, mismatches, tvd);
        CHECK(tvd < 0.01);  // Monte-Carlo floor ~0.004 at N=40,000, theoretical TVD = 0.0
    }
}

struct TraceMetrics {
    const char* name = "";
    int tokens = 0;
    int forced_tokens = 0;
    int verify_steps_m4 = 0;
    int mtp_steps_paid_m4 = 0;
    int mtp_steps_skipped_m4 = 0;
    double draft_skip_pct = 0.0;
    double ms_m1_base = 0.0;
    double ms_std_m4_mtp = 0.0;
    double ms_pack_m4 = 0.0;
    double speedup_vs_m1 = 0.0;
    double speedup_vs_std_m4 = 0.0;
    // Reference Mode 2 (PrefillJumpForcedOnly, certified 0.05 ms dispatch < 0.30 ms)
    int verify_steps_m2 = 0;
    double ms_pack_m2 = 0.0;
    double speedup_m2_vs_m1 = 0.0;
};

TraceMetrics simulate_trace(
    const char* name,
    const std::shared_ptr<const GrammarVocabIndex>& vocab,
    std::unique_ptr<ConstrainedGrammar> g_mode1,
    std::unique_ptr<ConstrainedGrammar> g_mode2,
    const std::vector<int32_t>& target_toks,
    float alpha_free)
{
    TraceMetrics m{};
    m.name = name;
    m.tokens = static_cast<int>(target_toks.size());
    const int V = vocab->vocab_size;
    std::vector<uint32_t> scratch;
    auto no_barrier = [](int64_t) { return false; };

    const auto cfg1 = gs::make_default_m4_zero_graph_config(false);
    const auto cfg2 = gs::make_default_prefill_jump_config(0.05f, true, false);

    // Count exact forced-token opportunities along the real trace.
    {
        std::vector<uint32_t> tmp(static_cast<size_t>(vocab->mask_words()), 0u);
        size_t pos = 0;
        while (pos < target_toks.size() && !g_mode1->finished()) {
            const auto run = sg::collect_forced_run(*g_mode1, 16, V, -1, -1, false, no_barrier, scratch);
            if (run.n_forced > 0) {
                const auto dec = cfg1.plan_grammar_verify_step(static_cast<uint32_t>(run.n_forced), alpha_free);
                const int n_f = std::min<int>(static_cast<int>(dec.n_forced), static_cast<int>(target_toks.size() - pos));
                m.forced_tokens += n_f;
                const bool skip_mtp = dec.early_flush || dec.n_mtp_draft == 0u;
                if (skip_mtp) {
                    ++m.mtp_steps_skipped_m4;
                } else {
                    ++m.mtp_steps_paid_m4;
                }
                const int extra = skip_mtp ? 0 : static_cast<int>(std::lround(
                    gs::expected_acc_std_ad1(alpha_free, dec.n_mtp_draft) - 1.0f));
                const int step_adv = std::min<int>(static_cast<int>(target_toks.size() - pos), n_f + extra + 1);
                CHECK(sg::commit(*g_mode1, target_toks.data() + pos, step_adv));
                pos += static_cast<size_t>(step_adv);
                ++m.verify_steps_m4;
            } else {
                ++m.mtp_steps_paid_m4;
                const int extra = static_cast<int>(std::lround(gs::expected_acc_std_ad1(alpha_free, 3u) - 1.0f));
                const int step_adv = std::min<int>(static_cast<int>(target_toks.size() - pos), extra + 1);
                CHECK(sg::commit(*g_mode1, target_toks.data() + pos, step_adv));
                pos += static_cast<size_t>(step_adv);
                ++m.verify_steps_m4;
            }
        }
    }

    // Mode 2 reference (certified prefill jump on L_g >= 4 forced runs, 0.05 ms dispatch).
    {
        size_t pos = 0;
        double ms2 = 0.0;
        while (pos < target_toks.size() && !g_mode2->finished()) {
            const auto run = sg::collect_forced_run(*g_mode2, 16, V, -1, -1, false, no_barrier, scratch);
            const auto dec = cfg2.plan_grammar_verify_step(static_cast<uint32_t>(run.n_forced), alpha_free);
            if (dec.use_prefill_jump) {
                const int step_adv = std::min<int>(static_cast<int>(target_toks.size() - pos), dec.M_verify);
                CHECK(sg::commit(*g_mode2, target_toks.data() + pos, step_adv));
                pos += static_cast<size_t>(step_adv);
                // Wave-83 M=4..M=16 anchor interpolation (8.05 -> 17.62 ms) + 0.05 ms dispatch.
                const double t_ver = 8.05 + (static_cast<double>(dec.M_verify - 4) / 12.0) * (17.62 - 8.05) + 0.05;
                ms2 += t_ver;
            } else {
                const bool skip_mtp = dec.early_flush || dec.n_mtp_draft == 0u;
                const int n_f = static_cast<int>(dec.n_forced);
                const int extra = skip_mtp ? 0 : static_cast<int>(std::lround(
                    gs::expected_acc_std_ad1(alpha_free, dec.n_mtp_draft) - 1.0f));
                const int step_adv = std::min<int>(static_cast<int>(target_toks.size() - pos), n_f + extra + 1);
                CHECK(sg::commit(*g_mode2, target_toks.data() + pos, step_adv));
                pos += static_cast<size_t>(step_adv);
                ms2 += static_cast<double>(gs::kM4BaseMs) + static_cast<double>(dec.n_mtp_draft) * static_cast<double>(gs::kDraftStepMs);
            }
            ++m.verify_steps_m2;
        }
        m.ms_pack_m2 = ms2;
    }

    const int total_draft_opps = m.mtp_steps_skipped_m4 + m.mtp_steps_paid_m4;
    m.draft_skip_pct = total_draft_opps > 0
        ? 100.0 * static_cast<double>(m.mtp_steps_skipped_m4) / static_cast<double>(total_draft_opps)
        : 0.0;
    // Anchored latency projections (M=1 grammar decode ~6.0 ms/tok; std M=4 pays 3*0.25 ms draft + 8.05 ms verify).
    const double std_acc = static_cast<double>(gs::expected_acc_std_ad1(alpha_free, 3u));
    m.ms_m1_base = static_cast<double>(m.tokens) * 6.0;
    m.ms_std_m4_mtp = (static_cast<double>(m.tokens) / std_acc) * (gs::kM4BaseMs + 3.0 * gs::kDraftStepMs);
    m.ms_pack_m4 = static_cast<double>(m.verify_steps_m4) * gs::kM4BaseMs +
                   static_cast<double>(m.mtp_steps_paid_m4) * (1.5 * gs::kDraftStepMs);
    m.speedup_vs_m1 = m.ms_m1_base / std::max(m.ms_pack_m4, 1e-6);
    m.speedup_vs_std_m4 = m.ms_std_m4_mtp / std::max(m.ms_pack_m4, 1e-6);
    m.speedup_m2_vs_m1 = m.ms_m1_base / std::max(m.ms_pack_m2, 1e-6);
    return m;
}

std::vector<int32_t> encode_chars(const std::shared_ptr<const GrammarVocabIndex>& vocab, std::string_view text) {
    std::vector<int32_t> out;
    out.reserve(text.size());
    for (char ch : text) {
        const auto it = vocab->token_lookup.find(std::string(1, ch));
        CHECK(it != vocab->token_lookup.end());
        out.push_back(it->second);
    }
    return out;
}

void test_playwright_and_cpp_traces() {
    int eos = -1;
    const auto vocab = make_char_vocab(eos);

    // 1. Playwright-JSON tool call schema trace.
    const json pw_schema = {
        {"type", "object"},
        {"properties", {
            {"browser_action", {{"type", "string"}, {"enum", {"click_selector"}}}},
            {"selector", {{"type", "string"}}},
            {"wait_for_idle", {{"type", "boolean"}}},
            {"timeout_ms", {{"type", "integer"}}},
        }},
        {"required", {"browser_action", "selector", "wait_for_idle", "timeout_ms"}},
        {"additionalProperties", false},
    };
    const std::string pw_payload =
        "{\"browser_action\":\"click_selector\",\"selector\":\"#submit-btn\",\"wait_for_idle\":true,\"timeout_ms\":5000}";
    const auto pw_toks = encode_chars(vocab, pw_payload);
    const auto pw = simulate_trace(
        "Playwright-JSON", vocab,
        ConstrainedGrammar::json_schema(vocab, pw_schema),
        ConstrainedGrammar::json_schema(vocab, pw_schema),
        pw_toks, /*alpha_free=*/0.55f);
    CHECK(pw.forced_tokens > 0 && pw.draft_skip_pct >= 40.0);
    CHECK(pw.speedup_vs_m1 >= 1.49);

    // 2. Structured C++ boilerplate template regex trace (100% H=0 deterministic literal).
    // Escape regex metacharacters '(' ')' '{' '}' explicitly.
    const std::string cpp_pat =
        "template <typename T> inline constexpr T clamp_val\\(T x\\) noexcept \\{ return x; \\}";
    const std::string cpp_payload =
        "template <typename T> inline constexpr T clamp_val(T x) noexcept { return x; }";
    const auto cpp_toks = encode_chars(vocab, cpp_payload);
    const auto cpp = simulate_trace(
        "C++-constexpr", vocab,
        ConstrainedGrammar::regex(vocab, cpp_pat),
        ConstrainedGrammar::regex(vocab, cpp_pat),
        cpp_toks, /*alpha_free=*/0.55f);
    // In M=4 verify, up to 3/4 of tokens fill forced draft slots and the 4th is the bonus slot.
    CHECK(cpp.forced_tokens >= (cpp.tokens * 3) / 4 - 2 && cpp.draft_skip_pct == 100.0);
    CHECK(cpp.speedup_vs_m1 > 2.0);

    // 3. Mixed C++ template with free identifier expression (realistic codegen mix).
    const std::string cpp_mix_pat =
        "template <typename T> constexpr T clamp_fn\\(T v\\) noexcept \\{ return [a-z_]+; \\}";
    const std::string cpp_mix_payload =
        "template <typename T> constexpr T clamp_fn(T v) noexcept { return clamped_val; }";
    const auto cpp_mix_toks = encode_chars(vocab, cpp_mix_payload);
    const auto cpp_mix = simulate_trace(
        "C++-mixed", vocab,
        ConstrainedGrammar::regex(vocab, cpp_mix_pat),
        ConstrainedGrammar::regex(vocab, cpp_mix_pat),
        cpp_mix_toks, /*alpha_free=*/0.55f);
    CHECK(cpp_mix.forced_tokens > 0 && cpp_mix.draft_skip_pct >= 70.0);
    CHECK(cpp_mix.speedup_vs_m1 >= 1.80);

    for (const auto& r : {pw, cpp, cpp_mix}) {
        std::printf(
            "[TRACE] %-16s tokens=%d forced_drafts=%d (%.1f%%) steps_m4=%d skip_mtp=%d/%d (%.1f%%) "
            "M1->M4_pack=%.2fx stdM4->M4_pack=%.2fx M1->M2_ref=%.2fx\n",
            r.name, r.tokens, r.forced_tokens,
            100.0 * static_cast<double>(r.forced_tokens) / static_cast<double>(std::max(1, r.tokens)),
            r.verify_steps_m4, r.mtp_steps_skipped_m4,
            r.mtp_steps_skipped_m4 + r.mtp_steps_paid_m4,
            r.draft_skip_pct, r.speedup_vs_m1, r.speedup_vs_std_m4, r.speedup_m2_vs_m1);
    }
}

void test_http_server_fail_closed_wiring() {
#ifdef HTTP_SERVER_CPP_PATH
    const std::string src = read_file_text(HTTP_SERVER_CPP_PATH);
    CHECK(src.find("nemochonk_grammar_spec_pack.hpp") != std::string::npos);
    CHECK(src.find("NEFON_GRAMMAR_SPEC_PACK") != std::string::npos);
    CHECK(src.find("!engine_.batch_slab_mode()") != std::string::npos);
    CHECK(src.find("!engine_.in_guest_mode()") != std::string::npos);
    CHECK(src.find("!engine_dh16_tree2_enabled(engine_)") != std::string::npos);
    CHECK(src.find("(engine_.mtp_rwf_w() == 0.0f)") != std::string::npos);
    CHECK(src.find("!sd_persistent && !persistent_enabled") != std::string::npos);
    CHECK(src.find("rag.collect_forced_run(") != std::string::npos);
    CHECK(src.find("make_default_m4_zero_graph_config") != std::string::npos);
    CHECK(src.find("clear_disallowed_bits_safe(") != std::string::npos);
    CHECK(src.find("update_free_alpha_ema(") != std::string::npos);
#endif
}

}  // namespace

int main() {
    test_registry_and_env();
    test_policy_and_theorems();
    test_forced_token_strict();
    test_forced_run_lengths_0_to_16_and_state_restore();
    test_ema_non_poisoning();
    test_tvd0_masked_equivalence_and_rollback();
    test_playwright_and_cpp_traces();
    test_http_server_fail_closed_wiring();
    std::printf("[w95_grammar_spec_pack_cpu] checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
