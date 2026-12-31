// Wave-83 Track 9: P0 Hotfixes Bundle CPU Verification Test (ASan/UBSan/LSan clean, 0% GPU)
//
// Covers all 4 P0 hotfixes on MegaSlot 1862bc2:
//   1. BUG #1: CMakeLists.txt removes -ffp-contract=off on the 5 hot EXL3 decode TUs
//      (keeping -amdgpu-enable-vopd=0) + demonstrates 1-ULP FMA vs mul+add drift.
//   2. BUG #2: NEFON_MTP_TOPK_OVERRIDE hoisted in emit_mtp_step_body for has_shortcut == true
//      so router_topk and psr_rerank renormalize top-k_mtp weights to cfg_.moe_routed_scale (3.16)
//      instead of truncating top-10 weights (~1.32); eager !graph_mode zeroes unused slots.
//   3. BUG #3: mtp_dense_nt_override_ wired to all launch_linear(mtp_.*) and
//      launch_exl3_ffn_clamped_relu2(mtp_.*) sites (incl. L17431/L36676 mtp_linear)
//      + nefon_nontemporal_weight_loads(M, 0) keeps 13.51 MiB mtp_linear in 96 MiB MALL.
//   4. BUG #4:
//      4A: decide_hot_tier_spill() allows solo spill above hot_vram_tier_tokens on W49A B=2..4
//          (fixes live :4481 rid=44 crash) and fails closed if another batch slot is active.
//      4B: kW49aBatchSlackFloorBytes lowered 128 -> 32 MiB (K=0) / 48 MiB (K>=1).
//      4C: NEFON_VERIFY_K_MAX registered in settings_registry.hpp (int, "0", [0, 7]).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "kernel_contract.cuh"
#include "nemochonk_engine.hpp"
#include "settings_registry.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void test_bug1_fma_contraction_and_cmake() {
    // 1. Demonstrate FMA vs separate mul+add rounding divergence (why -ffp-contract=off shifts EXL3 ULP).
    volatile float a = 1.0f + std::ldexp(1.0f, -12);
    volatile float b = 1.0f + std::ldexp(1.0f, -12);
    volatile float c = -(1.0f + std::ldexp(1.0f, -11));
    volatile float prod = a * b; // loses exact 2^-24 tail when rounded before add
    const float fused = std::fmaf(a, b, c); // exact 2^-24
    const float unfused = prod + c;         // 0.0f
    check(fused != unfused, "std::fmaf vs separate mul+add differs by rounding (exact 1-ULP mechanism)");
    check(std::fabs(fused - unfused) == std::ldexp(1.0f, -24), "FMA preserves exact 2^-24 tail lost by mul+add");

    // 2. If W83_SRC_ROOT is supplied, verify the exact Wave-81 5-TU block in nefon/CMakeLists.txt.
    if (const char* root = std::getenv("W83_SRC_ROOT"); root && root[0]) {
        const std::string cmake = read_text_file(std::string(root) + "/nefon/CMakeLists.txt");
        check(!cmake.empty(), "CMakeLists.txt readable");
        const size_t pos = cmake.find("foreach(_w81_novopd_tu");
        check(pos != std::string::npos, "foreach(_w81_novopd_tu block found");
        if (pos != std::string::npos) {
            const size_t end = cmake.find("endforeach()", pos);
            check(end != std::string::npos, "endforeach() found for _w81_novopd_tu");
            const std::string block = cmake.substr(pos, end - pos);
            check(block.find("-amdgpu-enable-vopd=0") != std::string::npos,
                  "5 hot EXL3 TUs keep -amdgpu-enable-vopd=0");
            check(block.find("-ffp-contract=off") == std::string::npos,
                  "5 hot EXL3 TUs MUST NOT pass -ffp-contract=off");
            for (const char* tu : {
                     "nemochonk_moe_pool_w2_group_2n.cu",
                     "moe_trellis_verify_sk_234.cu",
                     "moe_trellis_verify_sk_5_15_25.cu",
                     "moe_trellis_verify_sk_6_8_35.cu",
                     "moe_trellis_verify_multi.cu"}) {
                check(block.find(tu) != std::string::npos, tu);
            }
        }
    }
}

void test_bug2_mtp_topk_shortcut_renorm() {
    using hf::nemochonk::w78_t3a::resolve_mtp_topk_override;
    check(resolve_mtp_topk_override(-5, 10) == 10, "override -5 -> 10");
    check(resolve_mtp_topk_override(0, 10) == 10, "override 0 -> 10");
    check(resolve_mtp_topk_override(1, 10) == 1, "override 1 -> 1");
    check(resolve_mtp_topk_override(4, 10) == 4, "override 4 -> 4");
    check(resolve_mtp_topk_override(6, 10) == 6, "override 6 -> 6");
    check(resolve_mtp_topk_override(9, 10) == 9, "override 9 -> 9");
    check(resolve_mtp_topk_override(10, 10) == 10, "override 10 -> 10");
    check(resolve_mtp_topk_override(15, 10) == 10, "override 15 -> 10 (clamped)");

    // Simulate top-10 router scores (sum ~1.0, scaled to moe_routed_scale = 3.16f).
    const float raw_top10[10] = {0.130f, 0.115f, 0.105f, 0.095f, 0.092f, 0.090f, 0.088f, 0.086f, 0.085f, 0.084f};
    const float routed_scale = 3.16f;
    const int k_mtp = resolve_mtp_topk_override(4, 10);
    check(k_mtp == 4, "k_mtp == 4");

    float sum10 = 0.0f;
    for (int i = 0; i < 10; ++i) sum10 += raw_top10[i];
    float buggy_sum4 = 0.0f;
    for (int i = 0; i < k_mtp; ++i) buggy_sum4 += raw_top10[i] * (routed_scale / sum10);
    check(buggy_sum4 < 1.60f && buggy_sum4 > 1.20f,
          "buggy top-10 normalize then top-4 truncate shrinks weight sum from 3.16 -> ~1.45");

    float sum4 = 0.0f;
    for (int i = 0; i < k_mtp; ++i) sum4 += raw_top10[i];
    float fixed_sum4 = 0.0f;
    for (int i = 0; i < k_mtp; ++i) fixed_sum4 += raw_top10[i] * (routed_scale / sum4);
    check(std::fabs(fixed_sum4 - routed_scale) < 1e-5f,
          "fixed top-k_mtp router_topk renormalizes active weights to 3.16");

    // Simulate PSR rerank replacing slot 3 with a resident expert (score 0.070f).
    const float psr_scores[4] = {0.130f, 0.115f, 0.105f, 0.070f};
    float psr_sum = 0.0f;
    for (int i = 0; i < k_mtp; ++i) psr_sum += psr_scores[i];
    float psr_norm_sum = 0.0f;
    for (int i = 0; i < k_mtp; ++i) psr_norm_sum += psr_scores[i] * (routed_scale / psr_sum);
    check(std::fabs(psr_norm_sum - routed_scale) < 1e-5f,
          "fixed top-k_mtp psr_rerank renormalizes active weights to 3.16");

    // Source audit on emit_mtp_step_body inside nemochonk_engine.cu.
    if (const char* root = std::getenv("W83_SRC_ROOT"); root && root[0]) {
        const std::string eng = read_text_file(std::string(root) + "/nefon/csrc/nemochonk/nemochonk_engine.cu");
        const size_t fn = eng.find("auto emit_mtp_step_body =");
        check(fn != std::string::npos, "emit_mtp_step_body found");
        if (fn != std::string::npos) {
            const size_t sc = eng.find("if (mtp_.is_moe && mtp_.has_shortcut)", fn);
            const size_t non_sc = eng.find("if (!mtp_.has_shortcut)", sc);
            check(sc != std::string::npos && non_sc != std::string::npos && fn < sc && sc < non_sc,
                  "emit_mtp_step_body structure valid");
            const std::string pre = eng.substr(fn, sc - fn);
            check(pre.find("const int k_mtp =") != std::string::npos,
                  "k_mtp hoisted BEFORE has_shortcut branch in emit_mtp_step_body");
            const std::string sc_blk = eng.substr(sc, non_sc - sc);
            check(sc_blk.find("launch_nemochonk_router_topk(") != std::string::npos,
                  "shortcut router_topk found");
            check(sc_blk.find("launch_nemochonk_psr_rerank(") != std::string::npos,
                  "shortcut psr_rerank found");
            check(sc_blk.find("d_topk_ids_, d_topk_weights_, 1, mtp_.num_experts, k_mtp") != std::string::npos,
                  "shortcut router_topk uses k_mtp");
            check(sc_blk.find("1, mtp_.num_experts, k_mtp,") != std::string::npos,
                  "shortcut psr_rerank uses k_mtp");
            check(sc_blk.find("d_router_logits_, mtp_.router_biases, cfg_.moe_bias_on_logits, cfg_.moe_routed_scale,\n                d_topk_ids_, d_topk_weights_, 1, mtp_.num_experts, cfg_.moe_top_k") == std::string::npos,
                  "no hardcoded cfg_.moe_top_k in shortcut router_topk");
            check(sc_blk.find("nemochonk_mtp_zero_unused_topk_kernel") != std::string::npos,
                  "eager shortcut branch zeroes unused slots [k_mtp, moe_top_k)");
        }
    }
}

void test_bug3_mtp_dense_nt_override_wiring() {
    // 1. nefon_nontemporal_weight_loads contract: override 0 disables NT for M<=17 (MALL hit!),
    //    and M > 17 always returns false so prefill is never disturbed.
    for (int m : {1, 2, 4, 5, 6, 8, 9, 17}) {
        check(!hf::nefon_nontemporal_weight_loads(m, 0),
              "nt_override=0 disables NT loads for verify/draft M<=17 (MALL hit)");
        check(hf::nefon_nontemporal_weight_loads(m, 1),
              "nt_override=1 forces NT loads for M<=17");
    }
    for (int m : {18, 64, 256, 1024}) {
        check(!hf::nefon_nontemporal_weight_loads(m, 0), "M>17 unaffected by nt_override=0");
        check(!hf::nefon_nontemporal_weight_loads(m, 1), "M>17 unaffected by nt_override=1");
        check(!hf::nefon_nontemporal_weight_loads(m, -1), "M>17 unaffected by nt_override=-1");
    }

    // 2. Exhaustive statement audit of nemochonk_engine.cu: every launch_linear(mtp_.*) and
    //    launch_exl3_ffn_clamped_relu2(mtp_.*) MUST pass mtp_dense_nt_override_.
    if (const char* root = std::getenv("W83_SRC_ROOT"); root && root[0]) {
        std::ifstream ifs(std::string(root) + "/nefon/csrc/nemochonk/nemochonk_engine.cu");
        std::vector<std::string> lines;
        std::string ln;
        while (std::getline(ifs, ln)) lines.push_back(std::move(ln));
        int missing_linear = 0;
        int missing_exl3_ffn = 0;
        for (size_t i = 0; i < lines.size(); ++i) {
            if (lines[i].find("launch_linear(mtp_.") != std::string::npos) {
                std::string stmt = lines[i];
                for (size_t j = i + 1; stmt.find(';') == std::string::npos && j < lines.size(); ++j) {
                    stmt += " " + lines[j];
                }
                if (stmt.find("mtp_dense_nt_override_") == std::string::npos) {
                    ++missing_linear;
                    std::fprintf(stderr, "MISSING mtp_dense_nt_override_ line %zu: %s\n", i + 1, stmt.c_str());
                }
            }
            if (lines[i].find("launch_exl3_ffn_clamped_relu2(") != std::string::npos) {
                std::string stmt = lines[i];
                for (size_t j = i + 1; stmt.find(';') == std::string::npos && j < lines.size(); ++j) {
                    stmt += " " + lines[j];
                }
                if (stmt.find("mtp_.") != std::string::npos &&
                    stmt.find("mtp_dense_nt_override_") == std::string::npos) {
                    ++missing_exl3_ffn;
                    std::fprintf(stderr, "MISSING mtp_dense_nt_override_ exl3_ffn line %zu: %s\n", i + 1, stmt.c_str());
                }
            }
        }
        check(missing_linear == 0, "ALL launch_linear(mtp_.*) pass mtp_dense_nt_override_");
        check(missing_exl3_ffn == 0, "ALL launch_exl3_ffn_clamped_relu2(mtp_.*) pass mtp_dense_nt_override_");
    }
}

void test_bug4a_hot_tier_spill_rid44() {
    using hf::nemochonk::w78_t3a::HotTierSpillDecision;
    using hf::nemochonk::w78_t3a::decide_hot_tier_spill;
    using hf::nemochonk::w78_t3a::w49a_non_slab_batch_ready_check;

    // Already spilled -> NoOp
    check(decide_hot_tier_spill(false, 300000, 262144, true, 4, false) == HotTierSpillDecision::NoOp,
          "inactive hot tier -> NoOp");
    // Exact boundary <= hot_vram_tier_tokens -> NoOp
    check(decide_hot_tier_spill(true, 262144, 262144, true, 4, false) == HotTierSpillDecision::NoOp,
          "at exact hot_vram_tier_tokens -> NoOp");
    // Live :4481 rid=44 solo crash case: MAX_BATCH=4, W49A=1, solo request crosses 262,144 -> Spill!
    check(decide_hot_tier_spill(true, 262145, 262144, true, 4, false) == HotTierSpillDecision::SpillToPageable,
          "rid=44 solo crossing 262,144 on W49A B=4 -> SpillToPageable");
    check(decide_hot_tier_spill(true, 335000, 262144, true, 2, false) == HotTierSpillDecision::SpillToPageable,
          "solo crossing 262,144 on W49A B=2 -> SpillToPageable");
    // Active non-zero batch slot conflict -> fail closed (never corrupt active slot or read OOB!)
    check(decide_hot_tier_spill(true, 262145, 262144, true, 4, true) == HotTierSpillDecision::FailOtherSlotActive,
          "crossing hot tier while another batch slot active -> FailOtherSlotActive");
    // Single-stream (B=1 or W49A off) -> SpillToPageable
    check(decide_hot_tier_spill(true, 262145, 262144, false, 1, false) == HotTierSpillDecision::SpillToPageable,
          "B=1 solo crossing -> SpillToPageable");
    check(decide_hot_tier_spill(true, 262145, 262144, false, 4, true) == HotTierSpillDecision::SpillToPageable,
          "W49A=0 crossing -> SpillToPageable");

    // While spilled, non_slab_batch_ready() MUST return false; once re-armed on reset, true again.
    check(!w49a_non_slab_batch_ready_check(true, true, false, 4, true, false, 262144, 65536, 2097152, true, true, false, false, true, true),
          "spilled W49A B=4 reports non_slab_batch_ready=false");
    check(w49a_non_slab_batch_ready_check(true, true, false, 4, true, true, 262144, 65536, 2097152, true, true, true, true, false, true),
          "re-armed W49A B=4 reports non_slab_batch_ready=true");
}

void test_bug4b_batch_slack_floor() {
    using hf::nemochonk::w78_t3a::kW49aBatchSlackFloorBytes;
    using hf::nemochonk::w78_t3a::kW49aBatchSlackFloorMtpBytes;
    using hf::nemochonk::w78_t3a::w49a_batch_slack_floor_bytes;
    using hf::nemochonk::w78_t3a::arm_hot_vram_tier_tokens_for_batch;

    check(kW49aBatchSlackFloorBytes == (32ULL << 20), "kW49aBatchSlackFloorBytes == 32 MiB");
    check(kW49aBatchSlackFloorMtpBytes == (48ULL << 20), "kW49aBatchSlackFloorMtpBytes == 48 MiB");
    check(w49a_batch_slack_floor_bytes(0) == (32ULL << 20), "floor(K=0) == 32 MiB");
    check(w49a_batch_slack_floor_bytes(1) == (48ULL << 20), "floor(K=1) == 48 MiB");
    check(w49a_batch_slack_floor_bytes(2) == (48ULL << 20), "floor(K=2) == 48 MiB");

    // Demonstrate old 128 MiB floor fails while new 32 MiB floor boots cleanly at B=4
    // when free arena headroom after expert+step5 is 69 MiB (e.g. 65,536 hot tokens = 36 MiB idx + 33 MiB slack).
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    const size_t expert_res = 20220ULL * kMiB;
    const size_t step5_res = 512ULL * kMiB;
    const size_t arena_tight = expert_res + step5_res + 69ULL * kMiB;

    bool shortfall_old = false;
    const int got_old = arm_hot_vram_tier_tokens_for_batch(
        8388608, 262144, 4, arena_tight, expert_res, step5_res, 0ULL, 128ULL * kMiB,
        72ULL, 256ULL, 8, 8, 512ULL * kMiB, 8ULL << 30, false, shortfall_old);
    check(shortfall_old && got_old == 0, "old 128 MiB floor fails closed on tight B=4 arena");

    bool shortfall_new = false;
    const int got_new = arm_hot_vram_tier_tokens_for_batch(
        8388608, 262144, 4, arena_tight, expert_res, step5_res, 0ULL, w49a_batch_slack_floor_bytes(0),
        72ULL, 256ULL, 8, 8, 512ULL * kMiB, 8ULL << 30, false, shortfall_new);
    check(!shortfall_new && got_new == 65536, "new 32 MiB floor (K=0) boots B=4 with hot_tokens=65536");

    // K=1 uses 48 MiB floor -> needs at least 48 + 36 = 84 MiB above expert+step5+dig for 65,536 hot tokens.
    bool shortfall_k1_tight = false;
    const int got_k1_tight = arm_hot_vram_tier_tokens_for_batch(
        8388608, 262144, 4, expert_res + step5_res + 80ULL * kMiB, expert_res, step5_res, 0ULL,
        w49a_batch_slack_floor_bytes(1), 72ULL, 256ULL, 8, 8, 512ULL * kMiB, 8ULL << 30, false, shortfall_k1_tight);
    check(shortfall_k1_tight && got_k1_tight == 0, "new 48 MiB floor (K=1) rejects 80 MiB headroom");

    bool shortfall_k1_ok = false;
    const int got_k1_ok = arm_hot_vram_tier_tokens_for_batch(
        8388608, 262144, 4, expert_res + step5_res + 85ULL * kMiB, expert_res, step5_res, 0ULL,
        w49a_batch_slack_floor_bytes(1), 72ULL, 256ULL, 8, 8, 512ULL * kMiB, 8ULL << 30, false, shortfall_k1_ok);
    check(!shortfall_k1_ok && got_k1_ok == 65536, "new 48 MiB floor (K=1) boots B=4 with hot_tokens=65536");
}

void test_bug4c_verify_k_max_registry() {
    namespace st = hf::settings;
    const auto* spec = st::find_spec("NEFON_VERIFY_K_MAX");
    check(spec != nullptr, "NEFON_VERIFY_K_MAX registered");
    if (spec) {
        check(spec->type == st::Type::Int, "NEFON_VERIFY_K_MAX is Int");
        check(std::strcmp(spec->default_value, "0") == 0, "NEFON_VERIFY_K_MAX default is '0'");
        check(spec->has_range && spec->min_value == 0.0 && spec->max_value == 15.0,
              "NEFON_VERIFY_K_MAX range is [0, 15]");
    }
    const auto rep_ok = st::validate({"NEFON_VERIFY_K_MAX=5"});
    check(rep_ok.ok() && rep_ok.unknown.empty() && rep_ok.warnings.empty() && rep_ok.is_active("NEFON_VERIFY_K_MAX"),
          "NEFON_VERIFY_K_MAX=5 validates with zero unknown/warnings/errors");
    const auto rep_m16 = st::validate({"NEFON_VERIFY_K_MAX=15"});
    check(rep_m16.ok() && rep_m16.unknown.empty() && rep_m16.warnings.empty() && rep_m16.is_active("NEFON_VERIFY_K_MAX"),
          "NEFON_VERIFY_K_MAX=15 validates with zero unknown/warnings/errors");
    const auto rep_oor = st::validate({"NEFON_VERIFY_K_MAX=17"});
    check(rep_oor.ok() && rep_oor.warnings.size() == 1u, "NEFON_VERIFY_K_MAX=17 warns out-of-range");
    const auto rep_bad = st::validate({"NEFON_VERIFY_K_MAX=abc"});
    check(!rep_bad.ok() && rep_bad.errors.size() == 1u, "NEFON_VERIFY_K_MAX=abc errors");
    check(st::find_spec("NEFON_MTP_VERIFY_K_MAX") != nullptr, "NEFON_MTP_VERIFY_K_MAX preserved");
}

} // namespace

int main() {
    test_bug1_fma_contraction_and_cmake();
    test_bug2_mtp_topk_shortcut_renorm();
    test_bug3_mtp_dense_nt_override_wiring();
    test_bug4a_hot_tier_spill_rid44();
    test_bug4b_batch_slack_floor();
    test_bug4c_verify_k_max_registry();
    std::printf("test_w83_p0_hotfixes_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
