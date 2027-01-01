#include "nemochonk_w127_b_mtp512_n48_trace.hpp"
#include "settings_registry.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <vector>

using namespace hf::nemochonk::w127b;

namespace {

void test_settings_registry_unique_and_defaults_off() {
    std::set<std::string_view> seen;
    bool found_enable = false;
    bool found_min_free = false;
    bool found_probe_gbs = false;
    bool found_trace_path = false;
    bool found_trace_max = false;

    for (const auto& s : hf::settings::registry()) {
        const std::string_view name = s.name;
        assert(seen.insert(name).second && "Duplicate setting name in settings_registry.hpp");
        if (name == "NEFON_MTP_FULL_512_OUTSIDE_ARENA") {
            assert(s.type == hf::settings::Type::Bool);
            assert(std::string_view(s.default_value) == "0");
            found_enable = true;
        } else if (name == "NEFON_MTP_OUTSIDE_MIN_FREE_MIB") {
            assert(s.type == hf::settings::Type::Int);
            assert(std::string_view(s.default_value) == "650");
            found_min_free = true;
        } else if (name == "NEFON_MTP_OUTSIDE_PROBE_MIN_GBS") {
            assert(s.type == hf::settings::Type::Float);
            assert(std::string_view(s.default_value) == "250");
            found_probe_gbs = true;
        } else if (name == "NEFON_N48_ROUTER_TRACE_PATH") {
            assert(s.type == hf::settings::Type::String);
            assert(std::string_view(s.default_value).empty());
            found_trace_path = true;
        } else if (name == "NEFON_N48_ROUTER_TRACE_MAX_TOKENS") {
            assert(s.type == hf::settings::Type::Int);
            assert(std::string_view(s.default_value) == "2048");
            found_trace_max = true;
        }
    }
    assert(found_enable && found_min_free && found_probe_gbs && found_trace_path && found_trace_max);
    std::printf("[T1] settings_registry unique (%zu total, 0 duplicates), all 5 W127-B defaults verified\n",
                seen.size());
}

void test_ttm_guard_free_floor_and_probe_rollback() {
    constexpr size_t kMiB = 1ULL << 20;
    constexpr size_t kLiveColdMtpBytes = 211778560ULL; // 133 cold MTP experts (~201.97 MiB)

    // 1) Disabled flag is always fail-closed.
    MtpOutsideArenaConfig cfg_off{};
    assert(!cfg_off.enabled);
    assert(evaluate_mtp_outside_precheck(cfg_off, true, 133, kLiveColdMtpBytes, 1003ULL * kMiB) ==
           MtpOutsideDecision::Disabled);

    // 2) Enabled flag with default 650 MiB floor & 250 GB/s probe threshold.
    MtpOutsideArenaConfig cfg_on{};
    cfg_on.enabled = true;
    assert(cfg_on.min_free_mib == 650ULL);
    assert(cfg_on.probe_min_gbs == 250.0);

    // Partial trunk -> refuse
    assert(evaluate_mtp_outside_precheck(cfg_on, false, 133, kLiveColdMtpBytes, 2000ULL * kMiB) ==
           MtpOutsideDecision::TrunkNotFull);
    // Already 512/512 -> NotNeededAlreadyFull
    assert(evaluate_mtp_outside_precheck(cfg_on, true, 0, kLiveColdMtpBytes, 2000ULL * kMiB) ==
           MtpOutsideDecision::NotNeededAlreadyFull);
    // Zero bytes -> ZeroBytes
    assert(evaluate_mtp_outside_precheck(cfg_on, true, 133, 0, 2000ULL * kMiB) ==
           MtpOutsideDecision::ZeroBytes);

    // Live Wave-126 Box64=0: 1003 MiB free - 201.97 MiB = 801.03 MiB >= 650 MiB -> Eligible
    assert(evaluate_mtp_outside_precheck(cfg_on, true, 133, kLiveColdMtpBytes, 1003ULL * kMiB) ==
           MtpOutsideDecision::Eligible);
    // Live Wave-126 Box64=1: 986 MiB free - 201.97 MiB = 784.03 MiB >= 650 MiB -> Eligible
    assert(evaluate_mtp_outside_precheck(cfg_on, true, 133, kLiveColdMtpBytes, 986ULL * kMiB) ==
           MtpOutsideDecision::Eligible);

    // Exact boundary: free == need + 650 MiB -> Eligible; 1 byte less -> InsufficientFreeFloor
    const size_t exact_free = kLiveColdMtpBytes + 650ULL * kMiB;
    assert(evaluate_mtp_outside_precheck(cfg_on, true, 133, kLiveColdMtpBytes, exact_free) ==
           MtpOutsideDecision::Eligible);
    assert(evaluate_mtp_outside_precheck(cfg_on, true, 133, kLiveColdMtpBytes, exact_free - 1ULL) ==
           MtpOutsideDecision::InsufficientFreeFloor);
    // Tight VRAM (800 MiB free -> 598 MiB left < 650 MiB) -> InsufficientFreeFloor
    assert(evaluate_mtp_outside_precheck(cfg_on, true, 133, kLiveColdMtpBytes, 800ULL * kMiB) ==
           MtpOutsideDecision::InsufficientFreeFloor);
    // Overflow safety: free < need or huge min_free_mib
    assert(evaluate_mtp_outside_precheck(cfg_on, true, 133, kLiveColdMtpBytes, 100ULL * kMiB) ==
           MtpOutsideDecision::InsufficientFreeFloor);
    {
        MtpOutsideArenaConfig cfg_huge = cfg_on;
        cfg_huge.min_free_mib = std::numeric_limits<size_t>::max();
        assert(evaluate_mtp_outside_precheck(cfg_huge, true, 133, kLiveColdMtpBytes, 10000ULL * kMiB) ==
               MtpOutsideDecision::InsufficientFreeFloor);
    }

    // 3) Probe chunk sizing & bandwidth calculation
    assert(compute_probe_chunk_bytes(kLiveColdMtpBytes) == (32ULL << 20));
    assert(compute_probe_chunk_bytes(1024ULL) == 512ULL);
    assert(compute_probe_chunk_bytes(256ULL) == 0ULL);

    // 32 MiB * 4 iters in 0.33554432 ms -> 400.0 GB/s (healthy RX 7900 XTX GDDR6)
    const double gbs_vram = compute_one_way_gbs(32ULL << 20, 4, 0.33554432);
    assert(std::fabs(gbs_vram - 400.0) < 0.01);
    assert(evaluate_mtp_outside_post_alloc(cfg_on, 795ULL * kMiB, gbs_vram) ==
           MtpOutsideDecision::Eligible);

    // TTM spill to PCIe/GTT: 32 MiB * 4 iters in 8.0 ms -> ~16.78 GB/s < 250 GB/s -> Rollback!
    const double gbs_ttm = compute_one_way_gbs(32ULL << 20, 4, 8.0);
    assert(gbs_ttm > 10.0 && gbs_ttm < 25.0);
    assert(evaluate_mtp_outside_post_alloc(cfg_on, 800ULL * kMiB, gbs_ttm) ==
           MtpOutsideDecision::ProbeBelowMinGbs);

    // Invalid / NaN / 0 ms probe -> 0.0 GB/s -> Rollback!
    assert(compute_one_way_gbs(32ULL << 20, 4, 0.0) == 0.0);
    assert(compute_one_way_gbs(32ULL << 20, 4, -1.0) == 0.0);
    assert(compute_one_way_gbs(32ULL << 20, 4, std::numeric_limits<double>::quiet_NaN()) == 0.0);
    assert(evaluate_mtp_outside_post_alloc(cfg_on, 800ULL * kMiB, std::numeric_limits<double>::quiet_NaN()) ==
           MtpOutsideDecision::ProbeBelowMinGbs);

    // Post-alloc free drop below floor even with high bandwidth -> Rollback!
    assert(evaluate_mtp_outside_post_alloc(cfg_on, 649ULL * kMiB, 420.0) ==
           MtpOutsideDecision::PostAllocBelowFreeFloor);
    // Exact boundary pass
    assert(evaluate_mtp_outside_post_alloc(cfg_on, 650ULL * kMiB, 250.0) ==
           MtpOutsideDecision::Eligible);
    assert(std::string_view(mtp_outside_decision_name(MtpOutsideDecision::ProbeBelowMinGbs)) ==
           "probe_below_min_gbs");

    std::printf("[T2] TTM-guard precheck, post-alloc floor, & D2D bandwidth rollback policy verified (vram=%.1f GB/s, ttm=%.1f GB/s)\n",
                gbs_vram, gbs_ttm);
}

void test_outside_arena_64bit_pointer_safety() {
    // Place arena and outside-arena slab > 32 GiB apart in 64-bit address space to prove
    // zero 32-bit offset truncation assumptions exist.
    const uintptr_t arena_base = 0x00007F0000000000ULL;
    const size_t    arena_bytes = 22700ULL << 20;
    const uintptr_t slab_base  = 0x00007F0800000000ULL; // +32 GiB from arena_base (> 2^32!)
    const size_t    slab_bytes = 211778560ULL;
    assert((slab_base - arena_base) > 0xFFFFFFFFULL);

    const uintptr_t exp_base = slab_base + 512ULL;
    const ExpertSubSpan good[6] = {
        {exp_base + 0ULL,       786432ULL, 256ULL}, // w1_trellis
        {exp_base + 786432ULL,  1536ULL,   2ULL},   // w1_suh (768 * f16)
        {exp_base + 787968ULL,  8192ULL,   2ULL},   // w1_svh (4096 * f16)
        {exp_base + 796160ULL,  786432ULL, 256ULL}, // w2_trellis
        {exp_base + 1582592ULL, 8192ULL,   2ULL},   // w2_suh
        {exp_base + 1590784ULL, 1536ULL,   2ULL},   // w2_svh
    };
    assert(verify_outside_arena_expert_spans(arena_base, arena_bytes, slab_base, slab_bytes, good, 6));

    // Reject arena/slab overlap
    assert(!verify_outside_arena_expert_spans(arena_base, arena_bytes, arena_base + (100ULL << 20), slab_bytes, good, 6));

    // Reject misaligned trellis
    ExpertSubSpan bad_align[6];
    std::memcpy(bad_align, good, sizeof(good));
    bad_align[0].addr += 4ULL;
    assert(!verify_outside_arena_expert_spans(arena_base, arena_bytes, slab_base, slab_bytes, bad_align, 6));

    // Reject out-of-bounds span (1 byte past slab end)
    ExpertSubSpan bad_oob[6];
    std::memcpy(bad_oob, good, sizeof(good));
    bad_oob[5].addr = slab_base + slab_bytes - 100ULL;
    bad_oob[5].bytes = 101ULL;
    assert(!verify_outside_arena_expert_spans(arena_base, arena_bytes, slab_base, slab_bytes, bad_oob, 6));

    // Reject null / zero slab
    assert(!verify_outside_arena_expert_spans(arena_base, arena_bytes, 0, slab_bytes, good, 6));
    assert(!verify_outside_arena_expert_spans(arena_base, arena_bytes, slab_base, 0, good, 6));

    std::printf("[T3] outside-arena 64-bit pointer & disjoint-slab invariants verified (delta=32 GiB > 2^32)\n");
}

void test_fp16_conversion_and_n48_trace_roundtrip() {
    // Verify exact binary layout sizes
    assert(sizeof(N48RouterTraceHeader) == 16);
    assert(sizeof(N48RouterTraceRecordHeader) == 8);
    assert(sizeof(N48RouterTraceRecord) == 1032);

    // FP32 <-> FP16 RNE corner cases
    assert(float_to_fp16_rne(0.0f) == 0x0000u);
    assert(float_to_fp16_rne(-0.0f) == 0x8000u);
    assert(float_to_fp16_rne(1.0f) == 0x3C00u);
    assert(float_to_fp16_rne(-1.0f) == 0xBC00u);
    assert(float_to_fp16_rne(65504.0f) == 0x7BFFu);
    assert(float_to_fp16_rne(65520.0f) == 0x7C00u);  // overflow -> +Inf
    assert(float_to_fp16_rne(-65520.0f) == 0xFC00u); // overflow -> -Inf
    assert(std::isinf(fp16_to_float(0x7C00u)) && fp16_to_float(0x7C00u) > 0.0f);
    assert(std::isinf(fp16_to_float(0xFC00u)) && fp16_to_float(0xFC00u) < 0.0f);
    assert(std::isnan(fp16_to_float(float_to_fp16_rne(std::numeric_limits<float>::quiet_NaN()))));
    assert(fp16_to_float(float_to_fp16_rne(1.5f)) == 1.5f);
    // Smallest positive subnormal: 2^-24
    const float min_sub = std::ldexp(1.0f, -24);
    assert(float_to_fp16_rne(min_sub) == 0x0001u);
    assert(fp16_to_float(0x0001u) == min_sub);

    // Default-OFF writer: zero work, zero file
    {
        N48RouterTraceWriter w_off;
        assert(!w_off.active());
        assert(w_off.remaining_token_budget() == 0u);
        float dummy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        assert(!w_off.record_layer_f32(0, 0, 0, 0, dummy, 4));
    }

    // Round-trip write & cap auto-disable test
    const std::string path = "/tmp/test_w127b_n48_router_trace.bin";
    std::remove(path.c_str());

    constexpr uint16_t kLayers = 28;
    constexpr uint32_t kMaxTokens = 3;
    {
        N48RouterTraceWriter w;
        assert(w.open(path, kLayers, 512, kMaxTokens, /*includes_mtp=*/true));
        assert(w.active());
        assert(w.remaining_token_budget() == kMaxTokens);

        std::vector<float> logits(512, 0.0f);
        for (uint32_t tok = 0; tok < kMaxTokens; ++tok) {
            const uint8_t is_draft = (tok == 2) ? 1u : 0u;
            for (uint16_t l = 0; l < kLayers; ++l) {
                for (int e = 0; e < 512; ++e) {
                    logits[static_cast<size_t>(e)] =
                        static_cast<float>(int(tok) * 7 - int(l)) * 0.25f + static_cast<float>(e - 256) * 0.015625f;
                }
                assert(w.record_layer_f32(tok, static_cast<uint16_t>(tok % 4), static_cast<uint8_t>(l),
                                          is_draft, logits.data(), 512));
            }
            // Also record MTP layer (layer_idx = 28, is_draft = 1)
            for (int e = 0; e < 512; ++e) {
                logits[static_cast<size_t>(e)] = static_cast<float>(e) * 0.0078125f - static_cast<float>(tok);
            }
            assert(w.record_layer_f32(tok, static_cast<uint16_t>(tok % 4), static_cast<uint8_t>(kLayers),
                                      1u, logits.data(), 512));

            const bool still_active = w.advance_tokens(1u);
            if (tok + 1u < kMaxTokens) {
                assert(still_active && w.active());
            } else {
                // Token cap hit -> automatically flushed, closed, and disabled!
                assert(!still_active && !w.active());
            }
        }
        assert(w.tokens_recorded() == kMaxTokens);
        assert(w.records_written() == static_cast<uint64_t>(kMaxTokens) * (kLayers + 1u));

        // Attempt to record after cap -> MUST fail cleanly and NOT grow file!
        assert(!w.record_layer_f32(99, 0, 0, 0, logits.data(), 512));
        assert(w.records_written() == static_cast<uint64_t>(kMaxTokens) * (kLayers + 1u));
    }

    // Read back and verify every single byte / header / record / FP16 logit!
    N48RouterTraceFile tf{};
    assert(read_n48_router_trace_file(path, tf));
    assert(std::memcmp(tf.header.magic, "N48R", 4) == 0);
    assert(tf.header.version == kN48RouterTraceVersion);
    assert(tf.header.num_moe_layers == kLayers);
    assert(tf.header.num_experts == 512);
    assert(tf.header.flags == kN48RouterTraceFlagIncludesMtp);
    assert(tf.header.max_tokens == kMaxTokens);
    assert(tf.records.size() == static_cast<size_t>(kMaxTokens) * (kLayers + 1u));

    size_t idx = 0;
    for (uint32_t tok = 0; tok < kMaxTokens; ++tok) {
        const uint8_t is_draft = (tok == 2) ? 1u : 0u;
        for (uint16_t l = 0; l < kLayers; ++l) {
            const auto& r = tf.records[idx++];
            assert(r.hdr.step_id == tok);
            assert(r.hdr.slot_id == static_cast<uint16_t>(tok % 4));
            assert(r.hdr.layer_idx == static_cast<uint8_t>(l));
            assert(r.hdr.is_draft == is_draft);
            for (int e : {0, 1, 127, 256, 511}) {
                const float orig =
                    static_cast<float>(int(tok) * 7 - int(l)) * 0.25f + static_cast<float>(e - 256) * 0.015625f;
                const uint16_t exp_h = float_to_fp16_rne(orig);
                assert(r.logits_fp16[e] == exp_h);
                assert(std::fabs(fp16_to_float(r.logits_fp16[e]) - orig) <= 1e-2f);
            }
        }
        const auto& rm = tf.records[idx++];
        assert(rm.hdr.step_id == tok);
        assert(rm.hdr.layer_idx == static_cast<uint8_t>(kLayers));
        assert(rm.hdr.is_draft == 1u);
        assert(rm.logits_fp16[256] == float_to_fp16_rne(2.0f - static_cast<float>(tok)));
    }
    std::remove(path.c_str());

    // Partial trace flushed cleanly on destructor before hitting max_tokens
    const std::string path_partial = "/tmp/test_w127b_n48_router_trace_partial.bin";
    std::remove(path_partial.c_str());
    {
        N48RouterTraceWriter wp;
        assert(wp.open(path_partial, kLayers, 512, 100, /*includes_mtp=*/false));
        float short_logits[4] = {1.0f, -2.0f, 3.5f, 0.5f};
        assert(wp.record_layer_f32(5, 2, 0, 0, short_logits, 4)); // tests zero-padding [4..511]
    }
    N48RouterTraceFile tfp{};
    assert(read_n48_router_trace_file(path_partial, tfp));
    assert(tfp.records.size() == 1u);
    assert(tfp.records[0].hdr.step_id == 5u);
    assert(tfp.records[0].hdr.slot_id == 2u);
    assert(fp16_to_float(tfp.records[0].logits_fp16[2]) == 3.5f);
    assert(tfp.records[0].logits_fp16[4] == 0u && tfp.records[0].logits_fp16[511] == 0u);
    std::remove(path_partial.c_str());

    std::printf("[T4] N48 Stage-0 router trace round-trip, FP16 RNE, zero-pad, & hard token-cap stop verified\n");
}

} // namespace

int main() {
    test_settings_registry_unique_and_defaults_off();
    test_ttm_guard_free_floor_and_probe_rollback();
    test_outside_arena_64bit_pointer_safety();
    test_fp16_conversion_and_n48_trace_roundtrip();
    std::printf("PASS Wave-127B CPU tests (TTM-guard + 64-bit outside-arena MTP + N48 Stage-0 router trace)\n");
    return 0;
}
