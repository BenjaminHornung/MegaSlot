// ============================================================================
// Wave-150-B (H154): CPU Verification Test for Pro7Opcode::DiffCacheKvRefresh=20
// + Dirty/Border Flags (0xC000) + TVD=0 Diff-Cache-KV Planner/Verifier (0% GPU)
// ============================================================================

#include "nemochonk_w150_b_diffcache_kv.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ps = hf::pro7_sidecar;
namespace w = hf::nemochonk::w150b;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (expr) {                                                               \
            ++g_pass;                                                             \
        } else {                                                                  \
            ++g_fail;                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr);\
        }                                                                         \
    } while (0)

static void test_abi_and_flags() {
    CHECK(ps::kPro7MaxOpcode == 20u);
    CHECK(static_cast<uint16_t>(ps::Pro7Opcode::DiffCacheKvRefresh) == 20u);
    CHECK(static_cast<uint16_t>(ps::Pro7Opcode::DsaDecodeSlotwise) == 19u);
    CHECK(ps::kShmAbiVer == 2u);
    CHECK(ps::kPro7FlagDiffDirty == 0x4000u);
    CHECK(ps::kPro7FlagDiffBorder == 0x8000u);
    CHECK(ps::kPro7FlagDiffDirtyPlusBorder == 0xC000u);
    CHECK((ps::kPro7FlagDiffMask & ps::kPro7FlagCoherentAppend) == 0u);
    CHECK(ps::kPro7CapDiffCacheKv == (1u << 26));
    CHECK(ps::required_cap_for_opcode(ps::Pro7Opcode::DiffCacheKvRefresh) == ps::kPro7CapDiffCacheKv);
    CHECK(sizeof(ps::Pro7ShmHeader) == 256u);
    CHECK(sizeof(ps::Pro7CmdDesc) == 64u);
    CHECK(sizeof(ps::Pro7RspDesc) == 64u);
    CHECK(sizeof(ps::Pro7SlotwiseHdr) == 256u);
    CHECK(sizeof(ps::Pro7DiffSpan) == 8u);
    CHECK(sizeof(ps::Pro7DiffCacheKvHdr) == 256u);
    CHECK(offsetof(ps::Pro7DiffCacheKvHdr, checksum) == 248u);
    CHECK(ps::diffcache_meta_bytes(ps::kDiffCacheMaxSpans) <= ps::Pro7ShmLayout::kQoSlotBytes);
    CHECK(w::kH154ExtraXtxVramBytes == 0ull);
    CHECK(w::kH154FootprintBytes <= w::kH154Pro7BudgetBytes);
}

static void test_fail_closed_validation() {
    constexpr uint64_t qsb = ps::Pro7ShmLayout::kQoSlabBytes;
    constexpr uint64_t asb = ps::Pro7ShmLayout::kAppendSlabBytes;
    constexpr uint64_t max_tok = 6201031ull;

    // 1. Dirty/Border bits (0xC000) MUST be rejected on non-Opcode-20 commands!
    {
        ps::Pro7CmdDesc noop{};
        noop.seq = 1u;
        noop.opcode = static_cast<uint16_t>(ps::Pro7Opcode::Noop);
        noop.flags = ps::kPro7FlagDiffDirty;
        ps::sign_cmd(noop);
        CHECK(!ps::validate_cmd(noop, qsb, asb, max_tok, 1u, max_tok, ps::kPro7CapDiffCacheKv));

        noop.flags = ps::kPro7FlagDiffBorder;
        ps::sign_cmd(noop);
        CHECK(!ps::validate_cmd(noop, qsb, asb, max_tok, 1u, max_tok, ps::kPro7CapDiffCacheKv));

        noop.flags = ps::kPro7FlagDiffDirtyPlusBorder;
        ps::sign_cmd(noop);
        CHECK(!ps::validate_cmd(noop, qsb, asb, max_tok, 1u, max_tok, ps::kPro7CapDiffCacheKv));
    }

    // 2. Valid Opcode 20 plan & command.
    std::vector<uint32_t> prev(16u, 100u);
    std::vector<uint32_t> cur = prev;
    cur[4] = 900u;
    cur[5] = 901u;
    cur[10] = 902u;

    w::DiffCachePlanConfig cfg{};
    cfg.slot_id = 0u;
    cfg.num_layers = ps::kDsaLayers;
    cfg.block_size = 16u;
    cfg.base_kv_pos = 128u;
    cfg.max_border_per_block = 9u;
    cfg.include_border = true;

    const auto plan = w::plan_diff_cache_kv(prev.data(), cur.data(), 16u, cfg);
    CHECK(plan.ok);
    CHECK(!plan.fallback_full_refresh);
    CHECK(plan.dirty_tokens == 3u);
    CHECK(plan.border_tokens == 4u); // {3, 6, 9, 11}
    CHECK(plan.total_refresh_tokens == 7u);
    CHECK(plan.extra_xtx_vram_bytes == 0ull);
    CHECK(plan.within_pro7_budget);

    const uint32_t meta_b = static_cast<uint32_t>(ps::diffcache_meta_bytes(static_cast<uint32_t>(plan.spans.size())));
    const auto cmd = w::build_diffcache_cmd(plan, 42u, ps::kLayerAll, 0ull, meta_b);

    // Missing capability bit -> fail closed!
    CHECK(!ps::validate_cmd(cmd, qsb, asb, max_tok, 1u, max_tok, 0u));
    // With capability bit -> accepted!
    CHECK(ps::validate_cmd(cmd, qsb, asb, max_tok, 1u, max_tok, ps::kPro7CapDiffCacheKv));
    CHECK(ps::pro7_validate_diffcache_hdr_and_spans(
        plan.hdr, plan.spans.data(), static_cast<uint32_t>(plan.spans.size()), cmd, 1u, max_tok));

    // Missing kPro7FlagDiffDirty on Opcode 20 -> rejected!
    {
        auto bad = cmd;
        bad.flags = ps::kPro7FlagDiffBorder;
        ps::sign_cmd(bad);
        CHECK(!ps::validate_cmd(bad, qsb, asb, max_tok, 1u, max_tok, ps::kPro7CapDiffCacheKv));
    }

    // Corrupt payload CRC -> rejected!
    {
        auto bad_spans = plan.spans;
        bad_spans[0].token_pos += 1u;
        CHECK(!ps::pro7_validate_diffcache_hdr_and_spans(
            plan.hdr, bad_spans.data(), static_cast<uint32_t>(bad_spans.size()), cmd, 1u, max_tok));
    }

    // Overlapping spans -> rejected even with recomputed CRC/checksum!
    {
        auto ov_spans = plan.spans;
        ov_spans[1].token_pos = ov_spans[0].token_pos; // overlap!
        auto ov_hdr = plan.hdr;
        ps::sign_diffcache_hdr(ov_hdr, ov_spans.data(), static_cast<uint32_t>(ov_spans.size()));
        CHECK(!ps::pro7_validate_diffcache_hdr_and_spans(
            ov_hdr, ov_spans.data(), static_cast<uint32_t>(ov_spans.size()), cmd, 1u, max_tok));
    }

    // Unsorted spans -> rejected even with recomputed CRC/checksum!
    {
        auto us_spans = plan.spans;
        std::swap(us_spans[0], us_spans[1]);
        auto us_hdr = plan.hdr;
        ps::sign_diffcache_hdr(us_hdr, us_spans.data(), static_cast<uint32_t>(us_spans.size()));
        CHECK(!ps::pro7_validate_diffcache_hdr_and_spans(
            us_hdr, us_spans.data(), static_cast<uint32_t>(us_spans.size()), cmd, 1u, max_tok));
    }

    // Out-of-bounds span -> rejected!
    {
        auto oob_spans = plan.spans;
        oob_spans.back().token_pos = cfg.base_kv_pos + 16u; // outside window
        auto oob_hdr = plan.hdr;
        ps::sign_diffcache_hdr(oob_hdr, oob_spans.data(), static_cast<uint32_t>(oob_spans.size()));
        CHECK(!ps::pro7_validate_diffcache_hdr_and_spans(
            oob_hdr, oob_spans.data(), static_cast<uint32_t>(oob_spans.size()), cmd, 1u, max_tok));
    }

    // Border cap violation -> rejected!
    {
        auto cap_hdr = plan.hdr;
        cap_hdr.max_border_per_block = 2u; // plan has 4 border tokens in block 8!
        ps::sign_diffcache_hdr(cap_hdr, plan.spans.data(), static_cast<uint32_t>(plan.spans.size()));
        CHECK(!ps::pro7_validate_diffcache_hdr_and_spans(
            cap_hdr, plan.spans.data(), static_cast<uint32_t>(plan.spans.size()), cmd, 1u, max_tok));
    }

    // Full K4V2 payload size accepted; off-by-one payload size rejected!
    {
        const uint32_t full_b = static_cast<uint32_t>(
            ps::diffcache_kv_payload_bytes(static_cast<uint32_t>(plan.spans.size()),
                                           ps::kDsaLayers, plan.total_refresh_tokens, ps::kK4V2RowBytes));
        CHECK(full_b <= ps::Pro7ShmLayout::kQoSlotBytes);
        const auto cmd_full = w::build_diffcache_cmd(plan, 43u, ps::kLayerAll, 0ull, full_b);
        CHECK(ps::pro7_validate_diffcache_hdr_and_spans(
            plan.hdr, plan.spans.data(), static_cast<uint32_t>(plan.spans.size()), cmd_full, 1u, max_tok));
        const auto cmd_bad_sz = w::build_diffcache_cmd(plan, 44u, ps::kLayerAll, 0ull, full_b + 1u);
        CHECK(!ps::pro7_validate_diffcache_hdr_and_spans(
            plan.hdr, plan.spans.data(), static_cast<uint32_t>(plan.spans.size()), cmd_bad_sz, 1u, max_tok));
    }

    // Multi-slot mismatch -> rejected!
    {
        const auto cmd_ms = w::build_diffcache_cmd(plan, 45u, 2u, 0ull, meta_b, /*multi_slot=*/true);
        // hdr.num_layers == 8 while raw_layer == 2 -> must fail closed!
        CHECK(!ps::pro7_validate_diffcache_hdr_and_spans(
            plan.hdr, plan.spans.data(), static_cast<uint32_t>(plan.spans.size()), cmd_ms, 4u, max_tok / 4u));
    }
}

static void test_planner_border_cap_and_fallback() {
    // Border cap check: alternating dirty tokens create many border neighbors in a 16-tok block.
    std::vector<uint32_t> prev(16u, 1u);
    std::vector<uint32_t> cur = prev;
    cur[1] = 2u; cur[4] = 2u; cur[7] = 2u; cur[10] = 2u; cur[13] = 2u; // 5 dirty, up to 10 border candidates

    w::DiffCachePlanConfig cfg{};
    cfg.block_size = 16u;
    cfg.max_border_per_block = 4u;
    cfg.dirty_ratio_threshold = 0.75;
    cfg.include_border = true;

    const auto plan = w::plan_diff_cache_kv(prev.data(), cur.data(), 16u, cfg);
    CHECK(plan.ok);
    CHECK(!plan.fallback_full_refresh);
    CHECK(plan.dirty_tokens == 5u);
    CHECK(plan.border_tokens == 4u); // strictly capped!
    CHECK(plan.total_refresh_tokens == 9u);

    // High dirty ratio -> fail-closed fallback to full refresh!
    std::vector<uint32_t> heavy_cur(16u, 99u);
    const auto fb = w::plan_diff_cache_kv(prev.data(), heavy_cur.data(), 16u, cfg);
    CHECK(fb.ok);
    CHECK(fb.fallback_full_refresh);
    CHECK(fb.total_refresh_tokens == 16u);
    CHECK(fb.dirty_ratio == 1.0);
    CHECK(fb.within_pro7_budget);

    // No edits -> zero refresh tokens!
    const auto clean = w::plan_diff_cache_kv(prev.data(), prev.data(), 16u, cfg);
    CHECK(clean.ok);
    CHECK(!clean.fallback_full_refresh);
    CHECK(clean.total_refresh_tokens == 0u);
    CHECK(clean.spans.empty());

    // Invalid block size (not power of two) -> fail closed!
    w::DiffCachePlanConfig bad_cfg = cfg;
    bad_cfg.block_size = 12u;
    const auto bad = w::plan_diff_cache_kv(prev.data(), cur.data(), 16u, bad_cfg);
    CHECK(!bad.ok);
}

static void test_tvd_zero_verifier() {
    constexpr uint32_t kLen = 16u;
    constexpr uint32_t kDim = 8u;
    std::vector<uint32_t> prev_tok(kLen, 10u);
    std::vector<uint32_t> cur_tok = prev_tok;
    cur_tok[5] = 77u;
    cur_tok[6] = 78u;

    std::vector<float> prev_k(kLen * kDim), prev_v(kLen * kDim);
    std::vector<float> cur_k(kLen * kDim), cur_v(kLen * kDim);
    std::vector<float> query(kDim);
    for (uint32_t d = 0u; d < kDim; ++d) query[d] = 0.1f * static_cast<float>(d + 1u);
    for (uint32_t t = 0u; t < kLen; ++t) {
        for (uint32_t d = 0u; d < kDim; ++d) {
            const float val = 0.05f * static_cast<float>(t * kDim + d);
            prev_k[t * kDim + d] = val;
            prev_v[t * kDim + d] = -val;
            cur_k[t * kDim + d] = val;
            cur_v[t * kDim + d] = -val;
        }
    }
    // Causal/local-border edit on dirty {5, 6} + 1-hop border {4, 7}.
    for (uint32_t pos : {4u, 5u, 6u, 7u}) {
        for (uint32_t d = 0u; d < kDim; ++d) {
            cur_k[pos * kDim + d] += 0.75f + 0.02f * static_cast<float>(d);
            cur_v[pos * kDim + d] -= 0.50f + 0.01f * static_cast<float>(d);
        }
    }

    w::DiffCachePlanConfig cfg{};
    cfg.block_size = 16u;
    cfg.max_border_per_block = 9u;
    cfg.include_border = true;
    const auto plan = w::plan_diff_cache_kv(prev_tok.data(), cur_tok.data(), kLen, cfg);
    CHECK(plan.ok && !plan.fallback_full_refresh);
    CHECK(plan.dirty_tokens == 2u && plan.border_tokens == 2u);

    double max_diff = -1.0;
    double tvd = -1.0;
    const bool exact = w::verify_diffcache_tvd_zero(
        prev_k.data(), prev_v.data(), cur_k.data(), cur_v.data(),
        query.data(), kLen, kDim, plan, max_diff, tvd);
    CHECK(exact);
    CHECK(max_diff == 0.0);
    CHECK(tvd == 0.0);

    // Negative check: omitting border leaves stale token 4 -> verifier MUST catch non-zero TVD!
    w::DiffCachePlanConfig no_brd_cfg = cfg;
    no_brd_cfg.include_border = false;
    const auto plan_no_brd = w::plan_diff_cache_kv(prev_tok.data(), cur_tok.data(), kLen, no_brd_cfg);
    CHECK(plan_no_brd.ok && plan_no_brd.border_tokens == 0u);
    const bool exact_no_brd = w::verify_diffcache_tvd_zero(
        prev_k.data(), prev_v.data(), cur_k.data(), cur_v.data(),
        query.data(), kLen, kDim, plan_no_brd, max_diff, tvd);
    CHECK(!exact_no_brd);
    CHECK(max_diff > 0.0);
    CHECK(tvd > 0.0);
}

int main() {
    test_abi_and_flags();
    test_fail_closed_validation();
    test_planner_border_cap_and_fallback();
    test_tvd_zero_verifier();
    std::printf("test_w150_b_diffcache_kv_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
