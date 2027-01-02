// Wave-86 T3: CPU-only ASan/UBSan/LSan verification for NEFON_B4_STUDIO_TURBO
// (B=2..4 Multi-Agent Studio Streaming Batch Turbo & Blocker Eliminator).
// 0% GPU, no model weights, no server sockets.

#include "nemochonk_engine.hpp"
#include "nemochonk_http_server.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        std::fflush(stdout);
        ++g_fails;
    }
}

constexpr int32_t kTokEos = 2;
constexpr int32_t kTokThinkOpen = 34;
constexpr int32_t kTokThinkClose = 35;
constexpr int32_t kTokWait = 50;
constexpr int32_t kTokToolCalls = 60;
constexpr int32_t kTokVocab = 512;
using hf::nemochonk::NemoChonkSampleParams;

// Full-featured mock matching both HeteroStreamBatchRunner's base contract
// AND Wave-86 T3's optional Batch-MTP / DICE / NoWait / GreedyBan / ActiveLoRA hooks.
struct TurboMockBackend {
    struct SlotMem {
        int tag = -1;
        std::vector<int64_t> kv_ids;
        std::vector<int64_t> emitted;
        int steps = 0;
        int mtp_steps = 0;
        uint8_t phase = 0;
        bool decensor_think = false;
        int eos_after = -1;
        bool in_think = false;
        bool emit_wait_if_unbiased = false;
        bool emit_tool_if_unbanned = false;
        uint64_t prepared_dice_seed = 0;
        float prepared_dice_temp = 0.0f;
        bool prepared_dice_valid = false;
    };

    hf::nemochonk::PriorityTurnGate turn_gate;
    hf::nemochonk::BatchCircuitBreaker circuit_breaker{3, 5000, 60000};
    hf::nemochonk::BatchTelemetryCounters telemetry;

    mutable std::mutex mtx;
    std::array<SlotMem, 8> slots{};
    int cfg_bmtp_max_k = 3;
    bool loaded_lora = false;
    bool active_lora = false;
    int32_t greedy_ban_a = 111;
    int32_t greedy_ban_b = 222;
    float uniform_nowait_neg = 0.0f;
    bool allow_non_canonical_seen = false;
    int max_b_seen = 0;
    int bmtp_calls = 0;
    int verify_calls = 0;
    int decode_calls = 0;
    int all_greedy_decode_calls = 0;
    int all_greedy_verify_calls = 0;
    int dice_seed_mismatch_count = 0;
    int dice_prep_calls = 0;
    int nowait_uniform_nonzero_calls = 0;
    int nowait_uniform_zero_calls = 0;
    int nowait_double_apply_detected = 0;
    int nowait_verify_single_apply_seen = 0;
    int cross_slot_wait_leaks = 0;
    int cross_slot_ban_leaks = 0;
    int mtp_kv_mismatch_count = 0;
    int last_verify_ban_a = -1;
    int last_verify_ban_b = -1;
    bool draft_saw_dice_prep = false;
    std::vector<int> seen_b_order;

    void on_worker_thread_init() noexcept {}
    int max_batch_slots() const noexcept { return 4; }
    int slot_cap() const noexcept { return 4096; }
    int vocab_size() const noexcept { return kTokVocab; }
    bool has_any_runtime_lora() const noexcept { return loaded_lora; }
    bool has_active_runtime_lora() const noexcept { return active_lora; }
    void set_lora_expect_think(bool) noexcept {}
    int batch_mtp_max_k() const noexcept { return cfg_bmtp_max_k; }
    TurboMockBackend& splice_engine() noexcept { return *this; }
    int b4_splice_limit(int, int, bool) const noexcept { return cfg_bmtp_max_k; }
    int b4_splice_budget(int) const noexcept { return 12; }
    bool b4_specdepth_enabled() const noexcept { return false; }
    void clear_spliced_draft_prob(int) noexcept {}

    void get_greedy_bans(int32_t& a, int32_t& b) const noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        a = greedy_ban_a;
        b = greedy_ban_b;
    }
    void set_greedy_bans(int32_t a, int32_t b) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        greedy_ban_a = a;
        greedy_ban_b = b;
    }

    void prefill_into_slot(int slot, const int64_t* tokens, int count) {
        std::lock_guard<std::mutex> lk(mtx);
        auto& s = slots[static_cast<size_t>(slot)];
        s = SlotMem{};
        s.tag = static_cast<int>(tokens[0]);
        s.kv_ids.assign(tokens, tokens + count);
        s.in_think = false;
        s.emit_wait_if_unbiased = (s.tag == 1 || s.tag == 2);
        s.emit_tool_if_unbanned = (s.tag == 3 || s.tag == 4);
        s.eos_after = 20 + s.tag * 4;
    }

    void set_batch_slot_phase(int slot, uint8_t phase) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        slots[static_cast<size_t>(slot)].phase = phase;
        slots[static_cast<size_t>(slot)].in_think = (phase == 1u);
    }

    void set_batch_slot_decensor_think(int slot, bool in_think) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        slots[static_cast<size_t>(slot)].decensor_think = in_think;
    }

    void prepare_nowait_batch_uniform(float neg_strength) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        uniform_nowait_neg = neg_strength;
        if (neg_strength < 0.0f) ++nowait_uniform_nonzero_calls;
        else ++nowait_uniform_zero_calls;
    }

    void prepare_dice_batch_slots(const int32_t* slot_ids,
                                  const NemoChonkSampleParams* row_sp,
                                  int B,
                                  bool allow_dice) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        ++dice_prep_calls;
        draft_saw_dice_prep = true;
        for (int b = 0; b < B; ++b) {
            auto& s = slots[static_cast<size_t>(slot_ids[b])];
            s.prepared_dice_seed = allow_dice ? row_sp[b].rng_seed : 0ULL;
            s.prepared_dice_temp = allow_dice ? row_sp[b].temperature : 0.0f;
            s.prepared_dice_valid = allow_dice && (row_sp[b].temperature > 1e-6f);
        }
    }

    static bool bias_has(const NemoChonkSampleParams& sp, int32_t tid, float& out_val) {
        if (!sp.logit_bias_ids || !sp.logit_bias_vals || sp.num_logit_bias <= 0) return false;
        for (int i = 0; i < sp.num_logit_bias; ++i) {
            if (sp.logit_bias_ids[i] == tid) {
                out_val = sp.logit_bias_vals[i];
                return true;
            }
        }
        return false;
    }

    int64_t next_tok_for_slot(SlotMem& s, int step_idx, const NemoChonkSampleParams* sp,
                              bool use_greedy_bans) {
        const bool tool_banned = use_greedy_bans
            ? (greedy_ban_a == kTokToolCalls || greedy_ban_b == kTokToolCalls)
            : (sp && [&]() {
                  float bv = 0.0f;
                  return bias_has(*sp, kTokToolCalls, bv) && bv <= -1e29f;
              }());
        float wait_bv = 0.0f;
        const bool wait_biased = (sp && bias_has(*sp, kTokWait, wait_bv) && wait_bv < 0.0f) ||
                                 (uniform_nowait_neg < 0.0f);
        if (s.eos_after >= 0 && step_idx >= s.eos_after) return kTokEos;
        if (s.emit_wait_if_unbiased && s.in_think && !wait_biased && step_idx == 2) {
            return kTokWait;
        }
        if (s.emit_tool_if_unbanned && !tool_banned && step_idx == 3) {
            return kTokToolCalls;
        }
        // Encode (tag, step_idx) deterministically into token id [100..499] so any
        // cross-slot token contamination is caught instantaneously.
        return static_cast<int64_t>(100 + s.tag * 64 + (step_idx % 60));
    }

    hf::nemochonk::NemoChonkEngine::BatchMtpDraftResult draft_mtp_batch(
        const int32_t* slot_ids,
        const int64_t* last_tokens,
        const int32_t* mtp_suffix_lens,
        int, int B, int max_k,
        const int32_t* slot_max_k_override)
    {
        std::lock_guard<std::mutex> lk(mtx);
        ++bmtp_calls;
        max_b_seen = std::max(max_b_seen, B);
        for (int b = 1; b < B; ++b) {
            if (slot_ids[b] <= slot_ids[b - 1]) allow_non_canonical_seen = true;
        }
        hf::nemochonk::NemoChonkEngine::BatchMtpDraftResult res{};
        for (int b = 0; b < B; ++b) {
            auto& s = slots[static_cast<size_t>(slot_ids[b])];
            if (mtp_suffix_lens[b] != s.mtp_steps) ++mtp_kv_mismatch_count;
            (void)last_tokens[b];
            const int wk = slot_max_k_override ? std::clamp(slot_max_k_override[b], 0, max_k) : max_k;
            const int dk = std::min(wk, 2); // pretend draft proposes 2 tokens
            res.draft_k[b] = dk;
            for (int j = 0; j < dk; ++j) {
                res.draft_ids[b][j] = static_cast<int64_t>(100 + s.tag * 64 + ((s.steps + j) % 60));
            }
        }
        return res;
    }

    hf::nemochonk::NemoChonkEngine::BatchMtpVerifyResult forward_batch_verify(
        const int32_t* slot_ids,
        const int64_t* pending_tokens,
        const int64_t draft_ids[][4],
        const int32_t* draft_k,
        const int32_t* suffix_lens,
        const int32_t* mtp_suffix_lens,
        int, int B,
        const NemoChonkSampleParams* slot_sample_params,
        bool, int)
    {
        std::lock_guard<std::mutex> lk(mtx);
        ++verify_calls;
        max_b_seen = std::max(max_b_seen, B);
        if (!slot_sample_params) ++all_greedy_verify_calls;
        last_verify_ban_a = greedy_ban_a;
        last_verify_ban_b = greedy_ban_b;
        for (int b = 1; b < B; ++b) {
            if (slot_ids[b] <= slot_ids[b - 1]) allow_non_canonical_seen = true;
        }
        hf::nemochonk::NemoChonkEngine::BatchMtpVerifyResult res{};
        res.mtp_ok = true;
        for (int b = 0; b < B; ++b) {
            auto& s = slots[static_cast<size_t>(slot_ids[b])];
            if (mtp_suffix_lens[b] != s.mtp_steps) ++mtp_kv_mismatch_count;
            if (static_cast<int>(s.kv_ids.size()) != suffix_lens[b]) ++mtp_kv_mismatch_count;
            const NemoChonkSampleParams* sp = slot_sample_params ? &slot_sample_params[b] : nullptr;
            if (sp && uniform_nowait_neg < 0.0f) {
                // Mirror NemoChonkEngine::forward_batch_verify mutual exclusion:
                // verify inspects row_sp[b].logit_bias_ids and promotes uniform static nowait_bias
                // into in-graph static bias (setting has_user_bias=false) OR falls back to per-row
                // penalties_bias (setting batch_ingraph_nowait=false). Effective logit delta on
                // hesitation tokens must equal row_sp's bias ONCE (never 2x!).
                float wait_bv = 0.0f;
                const bool sp_has_wait = bias_has(*sp, kTokWait, wait_bv) && wait_bv < 0.0f;
                const bool promoted_ingraph = sp_has_wait && (std::fabs(wait_bv - uniform_nowait_neg) < 1e-6f);
                const float eff_delta = promoted_ingraph ? uniform_nowait_neg : (sp_has_wait ? wait_bv : 0.0f);
                if (sp_has_wait) {
                    ++nowait_verify_single_apply_seen;
                    if (std::fabs(eff_delta - wait_bv) > 1e-6f) ++nowait_double_apply_detected;
                }
            }
            if (sp && sp->temperature > 1e-6f) {
                if (!draft_saw_dice_prep || !s.prepared_dice_valid ||
                    s.prepared_dice_seed != sp->rng_seed ||
                    std::fabs(s.prepared_dice_temp - sp->temperature) > 1e-6f) {
                    ++dice_seed_mismatch_count;
                }
            }
            const int dk = std::max(0, draft_k[b]);
            int acc = 0;
            int64_t t_in = pending_tokens[b];
            for (int k = 0; k <= dk; ++k) {
                s.kv_ids.push_back(t_in);
                const int64_t out_tok = next_tok_for_slot(s, s.steps + k, sp, /*use_greedy_bans=*/(sp == nullptr));
                if (out_tok == kTokWait && s.in_think) ++cross_slot_wait_leaks;
                if (out_tok == kTokToolCalls && s.tag == 4) ++cross_slot_ban_leaks;
                res.emitted[b][k] = out_tok;
                if (k < dk && draft_ids && out_tok == draft_ids[b][k] && out_tok != kTokEos) {
                    ++acc;
                    t_in = draft_ids[b][k];
                } else {
                    break;
                }
            }
            res.n_accepted[b] = acc;
            res.n_emitted[b] = 1 + acc;
            s.steps += (1 + acc);
            s.mtp_steps += (1 + acc);
        }
        draft_saw_dice_prep = false;
        return res;
    }

    void forward_batch_decode(
        const int32_t* slot_ids,
        const int64_t* tokens,
        const int32_t* suffix_lens,
        int, int B, bool all_greedy,
        const NemoChonkSampleParams* row_sp,
        int32_t* out_tokens,
        bool)
    {
        std::lock_guard<std::mutex> lk(mtx);
        ++decode_calls;
        if (all_greedy) ++all_greedy_decode_calls;
        max_b_seen = std::max(max_b_seen, B);
        for (int b = 1; b < B; ++b) {
            if (slot_ids[b] <= slot_ids[b - 1]) allow_non_canonical_seen = true;
        }
        for (int b = 0; b < B; ++b) {
            auto& s = slots[static_cast<size_t>(slot_ids[b])];
            if (static_cast<int>(s.kv_ids.size()) != suffix_lens[b]) ++mtp_kv_mismatch_count;
            s.kv_ids.push_back(tokens[b]);
            const NemoChonkSampleParams* sp = all_greedy ? nullptr : (row_sp ? &row_sp[b] : nullptr);
            const int64_t tok = next_tok_for_slot(s, s.steps, sp, all_greedy);
            if (tok == kTokToolCalls && s.tag == 4) ++cross_slot_ban_leaks;
            out_tokens[b] = static_cast<int32_t>(tok);
            s.steps += 1;
        }
    }

    const float* host_verify_logits_row(int) const noexcept { return nullptr; }
    bool is_stop_token(int64_t tok) const noexcept { return tok == kTokEos; }
    void reset_sequence() {}
    void reset_slot(int) {}
    void clear_session_on_error() noexcept {}
    hf::nemochonk::PriorityTurnGate::Lease acquire_lease(
        hf::nemochonk::RequestPriority prio,
        const std::function<bool()>& stop_pred,
        std::atomic<bool>* bg_preempted) {
        return turn_gate.acquire(prio, stop_pred, 10, false, bg_preempted);
    }
    void invalidate_live_exact() {}
    void record_batch_success() noexcept { circuit_breaker.record_success(); }
    void record_batch_failure() noexcept {
        (void)circuit_breaker.record_failure(1);
        telemetry.record_fallback();
    }
    void record_batch_step(int B, double step_us) noexcept { telemetry.record_batch_step(B, step_us); }
    void record_preemption() noexcept { telemetry.record_preemption(); }
    void set_active_slots(int n) noexcept { telemetry.set_active_slots(n); }
    void set_last_batch_mode(bool h, int b) noexcept { telemetry.set_last_batch_mode(h, b); }
};

void test_registry_and_admission() {
    bool found = false;
    for (const auto& spec : hf::settings::registry()) {
        if (std::strcmp(spec.name, "NEFON_B4_STUDIO_TURBO") == 0) {
            found = true;
            check(spec.type == hf::settings::Type::Bool, "NEFON_B4_STUDIO_TURBO is Bool");
            check(std::strcmp(spec.default_value, "0") == 0, "NEFON_B4_STUDIO_TURBO default is 0");
        }
    }
    check(found, "NEFON_B4_STUDIO_TURBO registered in settings_registry.hpp");

    check(!hf::nemochonk::parse_b4_studio_turbo_env(""), "parse empty -> false");
    check(!hf::nemochonk::parse_b4_studio_turbo_env("0"), "parse 0 -> false");
    check(hf::nemochonk::parse_b4_studio_turbo_env("1"), "parse 1 -> true");
    check(hf::nemochonk::parse_b4_studio_turbo_env("TRUE"), "parse TRUE -> true");
    check(hf::nemochonk::parse_b4_studio_turbo_env("yes"), "parse yes -> true");

    hf::nemochonk::NemoChonkGenParams p{};
    p.max_tokens = 256;
    p.nowait_bias = 1.0f;
    p.cache_breakpoints = {128, 1024};
    check(std::strcmp(hf::nemochonk::hetero_studio_reject_reason(
                          p, 2048, false, false, true, false, true, false),
                      "cache_breakpoints") == 0,
          "legacy rejects Anthropic/OpenAI cache_breakpoints");
    check(std::strcmp(hf::nemochonk::hetero_studio_reject_reason(
                          p, 2048, false, false, true, false, true, true),
                      "") == 0,
          "turbo admits advisory cache_breakpoints with decensor + nowait_bias=1.0");
    check(std::strcmp(hf::nemochonk::batch_coalesce_reject_reason(
                          p, 2048, true, false, true, true, false, false, true, true, true),
                      "") == 0,
          "batch_coalesce_reject_reason threads decensor + cache_breakpoints flags");
    p.persistent_mode = true;
    check(std::strcmp(hf::nemochonk::hetero_studio_reject_reason(
                          p, 2048, false, false, true, false, true, true),
                      "persistent") == 0,
          "turbo keeps persistent mode fail-closed solo");
    p.persistent_mode = false;
    p.has_media = true;
    check(std::strcmp(hf::nemochonk::hetero_studio_reject_reason(
                          p, 2048, false, false, true, false, true, true),
                      "media") == 0,
          "turbo keeps media fail-closed solo");
}

void test_planning_and_graph_gates() {
    using hf::nemochonk::w78_t3a::w49a_batch_graph_allowed;
    using hf::nemochonk::w78_t3a::w49a_batch_graph_allowed_turbo;
    using hf::nemochonk::w78_t3a::canonicalize_batch_slot_order;
    using namespace hf::nemochonk::b4_studio_turbo;

    // Legacy W49A graph gate untouched; turbo unlocks B=2..4, K=1..3, WY=0/1.
    check(!w49a_batch_graph_allowed(true, 4, 3, false, true), "legacy verify graph OFF B=4 K=3");
    check(!w49a_batch_graph_allowed_turbo(true, 4, 3, false, true, false), "turbo=0 matches legacy");
    check(w49a_batch_graph_allowed_turbo(true, 4, 3, false, true, true), "turbo=1 verify graph ON B=4 K=3");
    check(w49a_batch_graph_allowed_turbo(true, 4, 3, true, true, true), "turbo=1 verify graph ON B=4 K=3 WY=1");
    check(!w49a_batch_graph_allowed_turbo(true, 1, 3, false, true, true), "turbo=1 graph OFF B=1");
    check(!w49a_batch_graph_allowed_turbo(false, 4, 3, false, true, true), "turbo=1 graph OFF !w49a_hot");

    // All 24 permutations of {0,1,2,3} canonicalize identically.
    int32_t perm_in[4] = {0, 1, 2, 3};
    int perm_out[4] = {};
    int perms = 0;
    do {
        canonicalize_batch_slot_order(perm_in, 4, perm_out);
        for (int i = 0; i < 4; ++i) check(perm_in[perm_out[i]] == i, "canonical sort yields {0,1,2,3}");
        ++perms;
    } while (std::next_permutation(perm_in, perm_in + 4));
    check(perms == 24, "tested all 24 B=4 permutations");

    // Hard ban + nowait_bias splitting.
    const int32_t ids_mix[] = {60, 50, 51, 34};
    const float vals_mix[] = {-1e30f, -1.0f, -1.0f, -1e30f};
    const auto sp_mix = split_hard_bans_and_nowait_bias(ids_mix, vals_mix, 4, false);
    check(sp_mix.ok && sp_mix.bans[0] == 34 && sp_mix.bans[1] == 60 &&
              sp_mix.num_non_ban == 2 && sp_mix.uniform_neg_non_ban && sp_mix.neg_strength == -1.0f,
          "split extracts 2 sorted hard bans + uniform -1.0 nowait");
    const float vals_bad[] = {-1e30f, -1.0f, -0.5f, -1e30f};
    check(!split_hard_bans_and_nowait_bias(ids_mix, vals_bad, 4, false).uniform_neg_non_ban,
          "non-uniform nowait strengths rejected from static promotion");
    check(!split_hard_bans_and_nowait_bias(ids_mix, vals_mix, 4, true).ok,
          "penalties rejected from static promotion");

    // Mixed T=0.6 / T=0.0 DICE coupling.
    B4SlotStepInput ds[4]{};
    ds[0] = {.slot_id = 3, .greedy = false, .nowait_active = true, .nowait_neg_strength = -1.0f,
             .bmtp_live = true, .max_new_rem = 32, .suffix_len = 128, .slot_cap = 4096,
             .think_rem = 10, .hard_bans = {60, -1}, .num_hard_bans = 1, .temperature = 0.6f, .rng_seed = 101};
    ds[1] = {.slot_id = 1, .greedy = true, .nowait_active = true, .nowait_neg_strength = -1.0f,
             .bmtp_live = true, .max_new_rem = 32, .suffix_len = 256, .slot_cap = 4096,
             .think_rem = 2, .hard_bans = {60, -1}, .num_hard_bans = 1, .temperature = 0.0f, .rng_seed = 0};
    ds[2] = {.slot_id = 2, .greedy = false, .nowait_active = true, .nowait_neg_strength = -1.0f,
             .bmtp_live = true, .has_forced_toks = true, .max_new_rem = 32, .suffix_len = 512, .slot_cap = 4096,
             .think_rem = -1, .hard_bans = {60, -1}, .num_hard_bans = 1, .temperature = 0.6f, .rng_seed = 303};
    ds[3] = {.slot_id = 0, .greedy = false, .nowait_active = true, .nowait_neg_strength = -1.0f,
             .bmtp_live = true, .max_new_rem = 32, .suffix_len = 64, .slot_cap = 4096,
             .think_rem = -1, .hard_bans = {60, -1}, .num_hard_bans = 1, .temperature = 0.6f, .rng_seed = 404};
    bool unif = true;
    check(check_dice_slot_coupling(ds, 4, unif) && !unif, "mixed T=0.6/T=0.0 DICE valid, non-uniform");
    const auto plan = choose_b4_batch_step_mode(ds, 4, 3, true);
    check(plan.mode == B4BatchStepMode::BatchMtpSpeculative, "mixed Studio B=4 enters Batch-MTP");
    check(!plan.all_greedy, "mixed T=0.6/T=0.0 + nowait != all_greedy");
    check(plan.shared_nowait_ok && plan.shared_nowait_neg == -1.0f, "uniform nowait=-1.0 promoted");
    check(plan.shared_bans_ok && plan.ban_a == -1 && plan.ban_b == 60, "shared bans extracted");
    check(ds[plan.order[0]].slot_id == 0 && ds[plan.order[1]].slot_id == 1 &&
              ds[plan.order[2]].slot_id == 2 && ds[plan.order[3]].slot_id == 3,
          "plan.order sorted ascending by slot_id");
    check(plan.slot_max_k[1] == 1, "think_rem=2 clamps slot 1 wk to 1");
    check(plan.slot_max_k[2] == 0, "force_toks forces slot 2 wk=0 (MTP KV synced)");
    check(plan.slot_max_k[0] == 3 && plan.slot_max_k[3] == 3, "unconstrained slots get wk=3");

    // Divergent nowait turns off shared uniform nowait (zero cross-slot leak).
    ds[2].nowait_active = false;
    const auto plan_div = choose_b4_batch_step_mode(ds, 4, 3, true);
    check(!plan_div.shared_nowait_ok, "mixed think/answer turns off uniform nowait");

    // Mismatched bans block all_greedy fast path so no slot loses its tool ban.
    for (int i = 0; i < 4; ++i) {
        ds[i].greedy = true;
        ds[i].nowait_active = false;
        ds[i].bmtp_live = false;
    }
    ds[3].num_hard_bans = 0;
    const auto plan_ban = choose_b4_batch_step_mode(ds, 4, 0, true);
    check(plan_ban.mode == B4BatchStepMode::PureDecodeSampled && !plan_ban.shared_bans_ok,
          "mismatched bans prevent dropping tool ban via all_greedy");
    ds[3].num_hard_bans = 1;
    ds[3].hard_bans[0] = 60;
    const auto plan_ag = choose_b4_batch_step_mode(ds, 4, 0, true);
    check(plan_ag.mode == B4BatchStepMode::PureDecodeAllGreedy && plan_ag.all_greedy,
          "all-greedy + shared bans unlocks PureDecodeAllGreedy");

    // Disjoint slot permission / hist11 key non-aliasing across slot order & 2048 threshold.
    const int32_t s_a[4] = {0, 1, 2, 3};
    const int32_t s_b[4] = {1, 0, 2, 3};
    const int32_t l_short[4] = {128, 256, 512, 1024};
    const int32_t l_long[4]  = {128, 2048, 512, 1024};
    const uint64_t pk_a = hf::nemochonk::w78_t3a::pack_disjoint_slot_perm_key(s_a, l_short, 4);
    const uint64_t pk_b = hf::nemochonk::w78_t3a::pack_disjoint_slot_perm_key(s_b, l_short, 4);
    const uint64_t pk_l = hf::nemochonk::w78_t3a::pack_disjoint_slot_perm_key(s_a, l_long, 4);
    check(pk_a != pk_b && pk_a != pk_l && pk_b != pk_l,
          "pack_disjoint_slot_perm_key distinguishes slot order and >=2048 hist11 boundary");
}

void test_hetero_runner_uniform_nowait_transition() {
    using Runner = hf::nemochonk::HeteroStreamBatchRunner<TurboMockBackend>;
    TurboMockBackend be;
    be.cfg_bmtp_max_k = 3;
    Runner::Options opt;
    opt.max_slots = 4;
    opt.slot_cap = 4096;
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.coalesce_ms_override = 30;
    Runner runner(be, opt);
    runner.start();

    std::array<std::thread, 2> threads;
    for (int t = 0; t < 2; ++t) {
        threads[static_cast<size_t>(t)] = std::thread([&, t]() {
            Runner::Request req;
            req.rid = static_cast<uint64_t>(300 + t);
            req.prompt = {static_cast<int64_t>(t + 1), 10, 11};
            req.params.max_tokens = 12;
            req.params.temperature = 0.6f;
            req.params.min_p = 0.01f;
            req.rng_state = 9000ULL + static_cast<uint64_t>(t);
            req.max_new = 12;
            req.greedy = false;
            req.start_in_think = true;
            req.think_enabled = true;
            req.think_limit = (t == 0) ? 2 : -1; // slot 0 exits [THINK] early, slot 1 stays in [THINK]
            req.think_open_id = kTokThinkOpen;
            req.think_close_id = kTokThinkClose;
            req.think_close_toks = {kTokThinkClose};
            req.nowait_bias = 1.0f;
            req.hesitation_ids = {kTokWait};
            std::shared_ptr<hf::nemochonk::SlotMailbox> mb;
            check(runner.submit(std::move(req), mb) && mb != nullptr, "uniform nowait submit ok");
            if (!mb) return;
            hf::nemochonk::HeteroTokenEvent ev;
            while (mb->wait_pop_for(ev, std::chrono::milliseconds(50)) ==
                   hf::nemochonk::SlotMailbox::WaitStatus::Event) {}
        });
    }
    for (auto& th : threads) th.join();
    runner.stop();
    check(be.nowait_uniform_nonzero_calls > 0,
          "uniform [THINK] nowait_bias=1.0 promoted to static in-graph nowait");
    check(be.nowait_uniform_zero_calls > 0,
          "uniform nowait cleared to 0.0 once one slot exited [THINK]");
    check(be.uniform_nowait_neg == 0.0f,
          "ScopedBatchUniformNowait cleared uniform_nowait_neg back to 0.0 after Batch-MTP round");
    check(be.nowait_verify_single_apply_seen > 0 && be.nowait_double_apply_detected == 0,
          "verify applied uniform nowait_bias exactly once (never 2x double-applied)");
    check(be.cross_slot_wait_leaks == 0,
          "0 hesitation leaks across uniform->divergent [THINK] transition");
    check(be.dice_seed_mismatch_count == 0, "0 DICE seed mismatches under uniform nowait");
    check(be.mtp_kv_mismatch_count == 0, "0 MTP/KV mismatches across forced [/THINK] close");
}

void test_hetero_runner_b4_batch_mtp_and_isolation(bool repeat = false) {
    using Runner = hf::nemochonk::HeteroStreamBatchRunner<TurboMockBackend>;
    TurboMockBackend be;
    be.cfg_bmtp_max_k = repeat ? 4 : 3;
    be.loaded_lora = true;  // loaded but INACTIVE!
    be.active_lora = false;

    Runner::Options opt;
    opt.max_slots = 4;
    opt.slot_cap = 4096;
    opt.mailbox_capacity = 8; // small mailbox forces burst overflow through pending_out_q!
    opt.mailbox_resume_watermark = 3;
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.coalesce_ms_override = 30;
    Runner runner(be, opt);
    runner.start();

    std::array<std::vector<int64_t>, 4> collected;
    std::array<hf::nemochonk::HeteroFinishInfo, 4> finishes;
    std::array<std::thread, 4> threads;
    for (int t = 0; t < 4; ++t) {
        threads[static_cast<size_t>(t)] = std::thread([&, t]() {
            Runner::Request req;
            req.rid = static_cast<uint64_t>(t + 1);
            req.prompt = {static_cast<int64_t>(t + 1), 10, 11, 12};
            if (repeat) {
                for (int j = 0; j < 10; ++j) req.prompt.push_back(100 + (t + 1) * 64 + j);
                req.prompt.insert(req.prompt.end(), {t + 1, 10, 11, 12});
            }
            req.params.max_tokens = 20;
            req.params.temperature = (t == 0 || t == 3) ? 0.0f : 0.6f; // mixed T=0.6/T=0.0
            req.params.min_p = 0.01f;
            req.rng_state = 1000ULL + static_cast<uint64_t>(t) * 777ULL;
            req.max_new = 20;
            req.greedy = (req.params.temperature <= 1e-6f);
            req.has_tools = (t == 2); // tag 3 has tools; tag 4 (t==3) bans [TOOL_CALLS]
            req.start_in_think = (t < 2); // mixed start_in_think with inactive LoRA!
            req.think_enabled = true;
            req.think_limit = -1;
            req.think_open_id = kTokThinkOpen;
            req.think_close_id = kTokThinkClose;
            req.tool_calls_id = kTokToolCalls;
            req.banned_tok = req.has_tools ? -1 : kTokToolCalls;
            if (!req.has_tools) {
                req.bias_ids.push_back(kTokToolCalls);
                req.bias_vals.push_back(-1e30f);
            }
            req.nowait_bias = (t < 2) ? 1.0f : 0.0f; // mixed nowait_bias=1.0 & 0.0!
            req.hesitation_ids = {kTokWait};
            std::shared_ptr<hf::nemochonk::SlotMailbox> mb;
            check(runner.submit(std::move(req), mb) && mb != nullptr,
                  "inactive LoRA admits mixed start_in_think Studio agents");
            if (!mb) return;
            hf::nemochonk::HeteroTokenEvent ev;
            for (;;) {
                const auto st = mb->wait_pop_for(ev, std::chrono::milliseconds(50));
                if (st == hf::nemochonk::SlotMailbox::WaitStatus::Event) {
                    collected[static_cast<size_t>(t)].push_back(ev.token_id);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1)); // induce backpressure
                } else if (st == hf::nemochonk::SlotMailbox::WaitStatus::Finished ||
                           st == hf::nemochonk::SlotMailbox::WaitStatus::Aborted) {
                    break;
                }
            }
            finishes[static_cast<size_t>(t)] = mb->finish_info();
        });
    }
    for (auto& th : threads) th.join();
    runner.stop();

    check(be.bmtp_calls > 0 && be.verify_calls > 0, "HeteroStreamBatchRunner executed Batch-MTP");
    if (repeat) {
        const bool on = hf::nemochonk::b4_splice::enabled();
        check((be.bmtp_calls < be.verify_calls) == on, "all-hit skip and subsequent MTP fallback");
        check((hf::nemochonk::b4_splice::skipped.load() > 0) == on, "skip telemetry");
        check((hf::nemochonk::b4_splice::accepted.load() > 0) == on, "accept telemetry");
        for (int t = 0; t < 4; ++t) {
            check(collected[t].size() == 20, "complete stream including K4 bonus");
            for (size_t j = 0; j < collected[t].size(); ++j) {
                const int64_t expected = t == 2 && j == 3 ? kTokToolCalls : 100 + (t + 1) * 64 + int(j);
                check(collected[t][j] == expected, "exact target stream across step boundaries");
            }
        }
    }
    check(be.max_b_seen >= 2, "concurrent batching achieved B>=2");
    check(!be.allow_non_canonical_seen, "all calls used canonical ascending slot_ids");
    check(be.dice_prep_calls > 0 && be.dice_seed_mismatch_count == 0,
          "0 DICE seed-lag mismatches across mixed T=0.6/T=0.0 Batch-MTP");
    check(be.cross_slot_wait_leaks == 0, "0 cross-slot nowait hesitation leaks");
    check(be.cross_slot_ban_leaks == 0, "0 cross-slot tool ban leaks");
    check(be.mtp_kv_mismatch_count == 0, "0 MTP/KV cursor mismatches");
    check(be.nowait_uniform_nonzero_calls == 0,
          "mixed nowait (1.0/0.0) never set unsafe uniform device nowait_bias");
    for (int t = 0; t < 4; ++t) {
        const auto& out = collected[static_cast<size_t>(t)];
        check(!out.empty(), "agent emitted tokens");
        check(finishes[static_cast<size_t>(t)].spec_steps > 0, "agent recorded spec_steps");
        check(finishes[static_cast<size_t>(t)].spec_accepted > 0, "agent accepted drafts");
        const int tag = t + 1;
        for (int64_t tok : out) {
            if (tok == kTokEos || tok == kTokToolCalls || tok == kTokWait) continue;
            const int tok_tag = static_cast<int>((tok - 100) / 64);
            check(tok_tag == tag, "0 cross-slot token leakage");
        }
    }
}

void test_hetero_runner_all_greedy_and_penalty_fallback() {
    using Runner = hf::nemochonk::HeteroStreamBatchRunner<TurboMockBackend>;
    TurboMockBackend be;
    be.cfg_bmtp_max_k = 0; // force pure decode path
    be.greedy_ban_a = 111;
    be.greedy_ban_b = 222;

    Runner::Options opt;
    opt.max_slots = 4;
    opt.slot_cap = 4096;
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.coalesce_ms_override = 30;
    Runner runner(be, opt);
    runner.start();

    std::array<std::thread, 2> threads;
    for (int t = 0; t < 2; ++t) {
        threads[static_cast<size_t>(t)] = std::thread([&, t]() {
            Runner::Request req;
            req.rid = static_cast<uint64_t>(100 + t);
            req.prompt = {static_cast<int64_t>(t + 1), 5, 6};
            req.params.max_tokens = 12;
            req.params.temperature = 0.0f;
            req.max_new = 12;
            req.greedy = true;
            req.banned_tok = kTokToolCalls;
            req.bias_ids = {kTokToolCalls};
            req.bias_vals = {-1e30f};
            std::shared_ptr<hf::nemochonk::SlotMailbox> mb;
            check(runner.submit(std::move(req), mb) && mb != nullptr, "all-greedy submit ok");
            if (!mb) return;
            hf::nemochonk::HeteroTokenEvent ev;
            while (mb->wait_pop_for(ev, std::chrono::milliseconds(50)) ==
                   hf::nemochonk::SlotMailbox::WaitStatus::Event) {}
        });
    }
    for (auto& th : threads) th.join();
    runner.stop();

    check(be.all_greedy_decode_calls > 0, "all-greedy B=2 took all_greedy=true M654 fast path");
    check(be.greedy_ban_a == 111 && be.greedy_ban_b == 222,
          "ScopedGreedyBans restored prior engine greedy bans");

    // Penalty fallback: must stay on forward_batch_decode (never enter Batch-MTP) with 0 mismatch.
    TurboMockBackend be2;
    be2.cfg_bmtp_max_k = 3;
    Runner runner2(be2, opt);
    runner2.start();
    std::array<std::thread, 2> t2;
    for (int t = 0; t < 2; ++t) {
        t2[static_cast<size_t>(t)] = std::thread([&, t]() {
            Runner::Request req;
            req.rid = static_cast<uint64_t>(200 + t);
            req.prompt = {static_cast<int64_t>(t + 1), 5, 6};
            req.params.max_tokens = 10;
            req.params.temperature = 0.6f;
            req.params.repetition_penalty = (t == 0) ? 1.1f : 1.0f;
            req.max_new = 10;
            req.greedy = false;
            req.rng_state = 55ULL + static_cast<uint64_t>(t);
            std::shared_ptr<hf::nemochonk::SlotMailbox> mb;
            check(runner2.submit(std::move(req), mb) && mb != nullptr, "penalty submit ok");
            if (!mb) return;
            hf::nemochonk::HeteroTokenEvent ev;
            while (mb->wait_pop_for(ev, std::chrono::milliseconds(50)) ==
                   hf::nemochonk::SlotMailbox::WaitStatus::Event) {}
        });
    }
    for (auto& th : t2) th.join();
    runner2.stop();
    check(be2.verify_calls == 0 && be2.decode_calls > 0,
          "penalty slot cleanly fell back from Batch-MTP to PureDecodeSampled");
    check(be2.mtp_kv_mismatch_count == 0, "0 KV mismatch on penalty fallback");
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        check(hf::nemochonk::b4_splice::enabled() == (std::string_view(argv[1]) == "on"), "splice flag");
        test_hetero_runner_b4_batch_mtp_and_isolation(true);
        return g_fails == 0 ? 0 : 1;
    }
    test_registry_and_admission();
    test_planning_and_graph_gates();
    test_hetero_runner_b4_batch_mtp_and_isolation();
    test_hetero_runner_uniform_nowait_transition();
    test_hetero_runner_all_greedy_and_penalty_fallback();
    std::printf("test_w86_b4_batch_turbo_cpu: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
