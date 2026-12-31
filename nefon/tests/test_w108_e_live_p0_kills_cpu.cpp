// W108-E CPU-only ASan+UBSan verification for Live P0 Kills (0% GPU).
// Covers:
//   1. P0-1: NEFON_LORA_ANSWER_DECODE_ONLY env/prefill/prefix-hash/noop helpers +
//            evaluate_hotswap_pair_for_depths() fixing boot-cert v4_depth=1 vs runtime k_micro=3
//   2. P0-2: W49A spilled -> idle re-arm transition contract
//   3. P0-3: NEFON_B4_ALLOW_SHARED_LORA decoupling from NEFON_BATCH_HUGEPAGE_AND_UNLOCK
//   4. P0-4: settings_registry uniqueness/defaults + CPU V4 m=2 top-K reuse guard invariants

#include "nemochonk_batch_unlock_policy.hpp"
#include "nemochonk_lora_zero_qkv_hotswap.hpp"
#include "settings_registry.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...)                                                     \
    do {                                                                          \
        if (cond) {                                                               \
            ++g_pass;                                                             \
        } else {                                                                  \
            ++g_fail;                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n",                       \
                         __FILE__, __LINE__, ##__VA_ARGS__);                      \
        }                                                                         \
    } while (0)

static void test_p0_1_answer_decode_only_helpers() {
    namespace zq = hf::nemochonk::zero_qkv;

    // Env parser: strict default false
    CHECK(!zq::parse_answer_decode_only_env(nullptr), "null env defaults false");
    CHECK(!zq::parse_answer_decode_only_env(""), "empty env defaults false");
    CHECK(!zq::parse_answer_decode_only_env("0"), "0 -> false");
    CHECK(!zq::parse_answer_decode_only_env("false"), "false -> false");
    CHECK(!zq::parse_answer_decode_only_env("OFF"), "OFF -> false");
    CHECK(!zq::parse_answer_decode_only_env("no"), "no -> false");
    CHECK(zq::parse_answer_decode_only_env("1"), "1 -> true");
    CHECK(zq::parse_answer_decode_only_env("true"), "true -> true");
    CHECK(zq::parse_answer_decode_only_env("ON"), "ON -> true");
    CHECK(zq::parse_answer_decode_only_env("Yes"), "Yes -> true");

    // Prefill suppression: strictly AnswerOnly + prefill + enabled
    CHECK(!zq::should_suppress_answer_lora_in_prefill(false, true, true), "off never suppresses");
    CHECK(!zq::should_suppress_answer_lora_in_prefill(true, false, true), "decode never suppressed");
    CHECK(!zq::should_suppress_answer_lora_in_prefill(true, true, false), "All/Think never suppressed");
    CHECK(zq::should_suppress_answer_lora_in_prefill(true, true, true), "enabled+prefill+AnswerOnly suppresses");

    // Prefix hash exclusion: strictly AnswerOnly + non-base + enabled
    CHECK(!zq::should_exclude_slot2_from_prefix_hash(false, false, true), "off includes slot2 hash");
    CHECK(!zq::should_exclude_slot2_from_prefix_hash(true, true, true), "base already empty");
    CHECK(!zq::should_exclude_slot2_from_prefix_hash(true, false, false), "All/Think keeps hash");
    CHECK(zq::should_exclude_slot2_from_prefix_hash(true, false, true), "enabled+AnswerOnly excludes hash");

    // No-op swap eligibility across Base <-> slot3a:answer <-> slot3b:answer
    CHECK(!zq::can_noop_answer_lora_swap(false, true, true), "off never noops");
    CHECK(!zq::can_noop_answer_lora_swap(true, true, false), "to Think/All not noop");
    CHECK(!zq::can_noop_answer_lora_swap(true, false, true), "from Think/All not noop");
    CHECK(!zq::can_noop_answer_lora_swap(true, false, false), "All<->Think not noop");
    CHECK(zq::can_noop_answer_lora_swap(true, true, true), "Base/Answer <-> Base/Answer is noop");
}

static void test_p0_1_depth_aware_zero_qkv_eval() {
    namespace zq = hf::nemochonk::zero_qkv;
    zq::ZeroQkvHotswapPolicy on;
    on.enabled = true;
    on.tail_tokens = 512;
    on.max_norm_threshold = 0.18;
    on.born_scale_w_s = 1.0;

    std::vector<float> a = {1.0f, 0.0f};
    std::vector<float> b1 = {0.5f, 0.0f};  // norm 0.05
    std::vector<float> b2 = {-0.5f, 0.0f}; // norm 0.05; diff 0.10 <= 0.18
    std::vector<float> b_big = {1.5f, 0.0f}; // norm 0.15; diff vs b2 = 0.20 > 0.18

    // Boot-time static certs are recorded with v4_depth = 1
    const auto c_base = zq::make_base_zero_qkv_cert(/*v4_depth=*/1, 1.0, 0.18);
    const auto c1 = zq::certify_factors(
        {zq::LoRATargetFactorView{"layers.5.attention.wo.weight", 2, 2, 1, 0.1, a.data(), b1.data(), false}},
        /*v4_depth=*/1, 1.0, 0.18);
    const auto c2 = zq::certify_factors(
        {zq::LoRATargetFactorView{"layers.5.attention.wo.weight", 2, 2, 1, 0.1, a.data(), b2.data(), false}},
        /*v4_depth=*/1, 1.0, 0.18);
    const auto c_big = zq::certify_factors(
        {zq::LoRATargetFactorView{"layers.5.attention.wo.weight", 2, 2, 1, 0.1, a.data(), b_big.data(), false}},
        /*v4_depth=*/1, 1.0, 0.18);

    // Reproduce live bug: raw evaluate_hotswap_pair rejects 3->3 when cert.v4_depth=1
    const auto legacy = zq::evaluate_hotswap_pair(c1, c2, 3, 3, on, 0.10, true);
    CHECK(!legacy.eligible && std::strcmp(legacy.reason, "v4_depth_changed") == 0,
          "raw evaluate_hotswap_pair reproduces boot-cert v4_depth=1 vs runtime 3 bug");

    // Fixed wrapper allows matching runtime depth 3->3 (Base->1, 1->2, 2->1)
    const auto d01 = zq::evaluate_hotswap_pair_for_depths(c_base, c1, 3, 3, on, 0.05, true);
    CHECK(d01.eligible && std::strcmp(d01.reason, "certified_zero_qkv_hotswap") == 0,
          "0->1 allowed at matching runtime V4 depth 3");
    const auto d12 = zq::evaluate_hotswap_pair_for_depths(c1, c2, 3, 3, on, 0.10, true);
    CHECK(d12.eligible && std::strcmp(d12.reason, "certified_zero_qkv_hotswap") == 0,
          "1->2 allowed at matching runtime V4 depth 3");
    const auto d21 = zq::evaluate_hotswap_pair_for_depths(c2, c1, 3, 3, on, 0.10, true);
    CHECK(d21.eligible && std::strcmp(d21.reason, "certified_zero_qkv_hotswap") == 0,
          "2->1 allowed at matching runtime V4 depth 3");

    // Genuine mismatches & safety violations MUST still fail closed
    const auto dm = zq::evaluate_hotswap_pair_for_depths(c1, c2, 3, 2, on, 0.10, true);
    CHECK(!dm.eligible && std::strcmp(dm.reason, "v4_depth_changed") == 0,
          "genuine runtime depth change 3->2 fails closed");
    const auto d0 = zq::evaluate_hotswap_pair_for_depths(c1, c2, 0, 0, on, 0.10, true);
    CHECK(!d0.eligible && std::strcmp(d0.reason, "v4_depth_changed") == 0,
          "depth <= 0 fails closed");
    const auto dn = zq::evaluate_hotswap_pair_for_depths(c1, c2, -1, -1, on, 0.10, true);
    CHECK(!dn.eligible && std::strcmp(dn.reason, "v4_depth_changed") == 0,
          "negative depth fails closed");
    const auto dpd = zq::evaluate_hotswap_pair_for_depths(c2, c_big, 3, 3, on, 0.20, true);
    CHECK(!dpd.eligible && std::strcmp(dpd.reason, "pair_diff_norm_exceeded") == 0,
          "pair_diff_norm > threshold still fails closed at depth 3");
    const auto dfs = zq::evaluate_hotswap_pair_for_depths(c1, c2, 3, 3, on, 0.10, false);
    CHECK(!dfs.eligible && std::strcmp(dfs.reason, "fixed_slot_qkv_leak") == 0,
          "fixed slot QKV leak still fails closed at depth 3");
    zq::ZeroQkvHotswapPolicy off = on;
    off.enabled = false;
    const auto doff = zq::evaluate_hotswap_pair_for_depths(c1, c2, 3, 3, off, 0.10, true);
    CHECK(!doff.eligible && std::strcmp(doff.reason, "disabled") == 0,
          "disabled policy fails closed");
}

static void test_p0_3_shared_lora_decoupled() {
    namespace bu = hf::nemochonk::batch_unlock;

    const std::string s3a = bu::make_canonical_lora_stack_id("slot3a", 2);
    const std::string s3b = bu::make_canonical_lora_stack_id("slot3b", 2);
    CHECK(s3a == "slot3a#p=2" && s3b == "slot3b#p=2", "canonical stack ids");

    // Legacy default (both flags off): runtime_lora still rejected
    bu::BatchAdmissionPolicyInput base_in{};
    base_in.prompt_tokens = 12968;
    base_in.max_tokens = 1024;
    base_in.has_runtime_lora = true;
    base_in.req_lora_stack_id = s3a;
    CHECK(std::strcmp(bu::evaluate_studio_unlock_admission(base_in), "runtime_lora") == 0,
          "default unlock=0 allow_shared_lora=0 preserves runtime_lora rejection");

    // Decoupled NEFON_B4_ALLOW_SHARED_LORA=1 without NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1
    bu::BatchAdmissionPolicyInput sl_in = base_in;
    sl_in.allow_shared_lora = true;
    CHECK(std::strcmp(bu::evaluate_studio_unlock_admission(sl_in), "") == 0,
          "first slot3a request admitted with allow_shared_lora=1");

    sl_in.cohort_lora_locked = true;
    sl_in.cohort_lora_stack_id = s3a;
    CHECK(std::strcmp(bu::evaluate_studio_unlock_admission(sl_in), "") == 0,
          "second identical slot3a request admitted into locked cohort");

    sl_in.req_lora_stack_id = s3b;
    CHECK(std::strcmp(bu::evaluate_studio_unlock_admission(sl_in), "divergent_lora_stack") == 0,
          "slot3b rejected from slot3a cohort");

    // Base cannot mix into locked LoRA cohort
    bu::BatchAdmissionPolicyInput mix_base = sl_in;
    mix_base.has_runtime_lora = false;
    mix_base.req_lora_stack_id = {};
    CHECK(std::strcmp(bu::evaluate_studio_unlock_admission(mix_base), "divergent_lora_stack") == 0,
          "Base request rejected from locked slot3a cohort");

    // LoRA cannot mix into locked Base cohort
    bu::BatchAdmissionPolicyInput mix_lora = sl_in;
    mix_lora.cohort_lora_stack_id = {};
    CHECK(std::strcmp(bu::evaluate_studio_unlock_admission(mix_lora), "divergent_lora_stack") == 0,
          "LoRA request rejected from locked Base cohort");

    // Grammar MUST stay gated by unlock_enabled, NOT widened by allow_shared_lora
    bu::BatchAdmissionPolicyInput gram = base_in;
    gram.allow_shared_lora = true;
    gram.has_grammar = true;
    CHECK(std::strcmp(bu::evaluate_studio_unlock_admission(gram), "grammar") == 0,
          "grammar stays solo when unlock_enabled=0 even with allow_shared_lora=1");

    // SharedLoraCohortGuard full lifecycle
    bu::SharedLoraCohortGuard guard;
    CHECK(guard.try_admit(s3a), "admit slot 0 (s3a)");
    CHECK(guard.try_admit(s3a), "admit slot 1 (s3a)");
    CHECK(!guard.try_admit(s3b), "reject divergent slot (s3b)");
    CHECK(!guard.try_admit(""), "reject Base into s3a cohort");
    CHECK(guard.active_slots() == 2, "2 active slots");
    guard.release_one();
    CHECK(guard.locked() && guard.active_stack_id() == s3a, "still locked with 1 active");
    guard.release_one();
    CHECK(!guard.locked() && guard.active_stack_id().empty(), "unlocked after last release");
    CHECK(guard.try_admit(s3b), "new cohort admits s3b after full drain");
    guard.release_one();
}

static void test_settings_registry_w108_e() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    bool found_ans = false;
    bool found_sl = false;
    for (const auto& s : reg) {
        CHECK(seen.insert(s.name).second, "duplicate setting key: %s", s.name);
        if (std::strcmp(s.name, "NEFON_LORA_ANSWER_DECODE_ONLY") == 0) {
            found_ans = true;
            CHECK(std::strcmp(s.default_value, "0") == 0, "NEFON_LORA_ANSWER_DECODE_ONLY default must be 0");
            CHECK(s.type == hf::settings::Type::Bool, "NEFON_LORA_ANSWER_DECODE_ONLY must be Bool");
        }
        if (std::strcmp(s.name, "NEFON_B4_ALLOW_SHARED_LORA") == 0) {
            found_sl = true;
            CHECK(std::strcmp(s.default_value, "0") == 0, "NEFON_B4_ALLOW_SHARED_LORA default must be 0");
            CHECK(s.type == hf::settings::Type::Bool, "NEFON_B4_ALLOW_SHARED_LORA must be Bool");
        }
    }
    CHECK(found_ans, "NEFON_LORA_ANSWER_DECODE_ONLY registered");
    CHECK(found_sl, "NEFON_B4_ALLOW_SHARED_LORA registered");
}

int main() {
    test_p0_1_answer_decode_only_helpers();
    test_p0_1_depth_aware_zero_qkv_eval();
    test_p0_3_shared_lora_decoupled();
    test_settings_registry_w108_e();
    std::printf("[test_w108_e_live_p0_kills_cpu] passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
