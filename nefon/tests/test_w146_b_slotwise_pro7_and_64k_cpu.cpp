// ============================================================================
// Wave-146-B CPU Unit Test (0% GPU):
//   1. N96-H39B Slotwise-Pro7 / Elastic-16 Coordinator:
//      - Exhaustive n_sp in [0..4], R in [0..16] decision matrix
//      - Pack/scatter bit-exact roundtrip for q_attn/q_idx/w_proj/attn_out/lse
//      - Edge row_in_slot = 15 & causal_per_row checks
//      - Malformed SlotDescriptor fail-closed rejections
//   2. Zero-ABI-Break DsaDecodeSlotwise = 19 & Pro7SlotwiseHdr (256 B):
//      - static_asserts for all ABI invariants & 140 KiB slot budgets
//      - validate_cmd & validate_slotwise_hdr exhaustive accept/reject matrix
//   3. Graph-key budget (8 M16 + 5 M12 + 3 B1 = 16, 0 extra) & slot_row_map hash
//   4. W145-D OculinkDmaSliceScheduler 64 KiB slice boundaries & P0 preemption
// ============================================================================

#include "pro7_w146_b_slotwise_e16.hpp"
#include "nemochonk_w143_d_pro7_m12_abi.hpp"
#include "pro7_w145_d_preempt_box2048_r4.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ps = hf::pro7_sidecar;
namespace w  = hf::nemochonk::w146b;
namespace wd = hf::nemochonk::w145d;
namespace w3 = hf::nemochonk::w143d;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

static void test_abi_invariants() {
    CHECK(sizeof(ps::Pro7CmdDesc) == 64u);
    CHECK(alignof(ps::Pro7CmdDesc) == 64u);
    CHECK(sizeof(ps::Pro7BatchSlotsHdr) == 128u);
    CHECK(alignof(ps::Pro7BatchSlotsHdr) == 64u);
    CHECK(sizeof(ps::Pro7SlotwiseHdr) == 256u);
    CHECK(alignof(ps::Pro7SlotwiseHdr) == 64u);
    CHECK(offsetof(ps::Pro7SlotwiseHdr, entries) == offsetof(ps::Pro7BatchSlotsHdr, entries));
    CHECK(ps::kShmAbiVer == 2u);
    CHECK(ps::kMaxDecodeM == 12u);
    CHECK(ps::kPro7MaxOpcode == 19u);
    CHECK(static_cast<uint16_t>(ps::Pro7Opcode::DsaDecodeSlotwise) == 19u);
    CHECK(ps::Pro7ShmLayout::kQoSlotBytes == 143360ull);
    CHECK(ps::Pro7ShmLayout::kAppendSlabOffset == 0x008C5000ull);
    CHECK(ps::slotwise_req_bytes(12u) == 111040ull);
    CHECK(ps::slotwise_rsp_bytes(12u) == 99072ull);
    CHECK(ps::slotwise_req_bytes(12u) <= ps::Pro7ShmLayout::kQoSlotBytes);
    CHECK(ps::slotwise_rsp_bytes(12u) <= ps::Pro7ShmLayout::kQoSlotBytes);
    CHECK(ps::Pro7ShmLayout::kQoSlotBytes - ps::slotwise_req_bytes(12u) == 32320ull);
    CHECK(ps::Pro7ShmLayout::kQoSlotBytes - ps::slotwise_rsp_bytes(12u) == 44288ull);
    for (uint32_t r = 1u; r <= 12u; ++r) {
        CHECK(w3::slotwise_fits_separate_qo_slot(r));
        CHECK(ps::slotwise_req_bytes(r) == 256ull + 9232ull * r);
        CHECK(ps::slotwise_rsp_bytes(r) == 8256ull * r);
    }
    CHECK(!w3::slotwise_fits_separate_qo_slot(0u));
    CHECK(!w3::slotwise_fits_separate_qo_slot(13u));

    // Graph-key budget: 8 M16 + 5 M12 + 3 B1 = 16, 0 extra.
    w::GraphKeyBudget ok_budget{};
    CHECK(w::total_graph_keys(ok_budget) == 16u);
    CHECK(w::verify_graph_key_budget(ok_budget));
    w::GraphKeyBudget bad_extra{8u, 5u, 3u, 1u};
    CHECK(!w::verify_graph_key_budget(bad_extra));
    w::GraphKeyBudget bad_total{9u, 5u, 3u, 0u};
    CHECK(!w::verify_graph_key_budget(bad_total));
}

static void test_exhaustive_decision_matrix() {
    constexpr uint64_t kStride = 1550208ull;
    // Exhaustive classify_slotwise_e16 over n_sp in [0..4], R in [0..16].
    for (uint32_t n_sp = 0u; n_sp <= 4u; ++n_sp) {
        for (uint32_t r = 0u; r <= 16u; ++r) {
            const auto mode = w::classify_slotwise_e16(n_sp, r);
            if (n_sp == 0u && r == 0u) {
                CHECK(mode == w::DispatchMode::XtxOnlyElastic16);
            } else if (n_sp == 0u || r == 0u) {
                CHECK(mode == w::DispatchMode::Invalid);
            } else if (n_sp <= 2u && r <= 12u) {
                CHECK(mode == w::DispatchMode::SlotwisePro7Elastic16);
            } else {
                CHECK(mode == w::DispatchMode::FallbackElastic12);
            }
        }
    }

    // Build real SlotDescriptor sets for every feasible (n_sp in [0..4], R in [0..16]).
    for (uint32_t n_sp = 0u; n_sp <= 4u; ++n_sp) {
        for (uint32_t r = 0u; r <= 16u; ++r) {
            if (n_sp == 0u && r > 0u) continue;
            if (n_sp > 0u && r < n_sp) continue; // each spilled slot has >= 1 row
            w::SlotDescriptor slots[4]{};
            uint32_t off = 0u;
            uint32_t rem = r;
            for (uint32_t s = 0u; s < 4u; ++s) {
                slots[s].slot_id = s;
                slots[s].row_off = off;
                slots[s].past_len = 100000u + s * 1000u;
                slots[s].hot_prefix_end = 16384u;
                slots[s].topk = 2048u;
                if (s < n_sp) {
                    const uint32_t left_sp = n_sp - s;
                    uint32_t take = (left_sp == 1u) ? rem : 1u;
                    if (take > 16u) continue;
                    slots[s].row_len = take;
                    slots[s].spilled_to_pro7 = true;
                    rem -= take;
                } else {
                    slots[s].row_len = 2u; // resident hot-XTX slot
                    slots[s].spilled_to_pro7 = false;
                }
                off += slots[s].row_len;
            }
            if (rem != 0u) continue; // skip splits where last slot would exceed 16

            const auto plan = w::build_slotwise_plan(slots, 4u, kStride);
            CHECK(!plan.fail_closed);
            CHECK(plan.n_spilled_slots == n_sp);
            CHECK(plan.n_spilled_rows == r);
            if (n_sp == 0u && r == 0u) {
                CHECK(plan.mode == w::DispatchMode::XtxOnlyElastic16);
                CHECK(plan.xtx_elastic_cap == 16u);
                CHECK(!plan.uses_single_slotwise_rpc);
            } else if (n_sp <= 2u && r <= 12u) {
                CHECK(plan.mode == w::DispatchMode::SlotwisePro7Elastic16);
                CHECK(plan.xtx_elastic_cap == 16u);
                CHECK(plan.uses_single_slotwise_rpc);
                CHECK(plan.hdr.n_rows == r);
                CHECK(ps::validate_slotwise_hdr(plan.hdr, r, 4u, kStride));
                CHECK(plan.slot_row_map_hash != 0ull);
                for (uint32_t k = r; k < 12u; ++k) {
                    CHECK(plan.slot_row_map[k] == w::kInvalidSlotRow);
                }
            } else {
                CHECK(plan.mode == w::DispatchMode::FallbackElastic12);
                CHECK(plan.xtx_elastic_cap == 12u);
                CHECK(!plan.uses_single_slotwise_rpc);
            }
        }
    }
}

static void test_pack_scatter_roundtrip_and_hash() {
    constexpr uint64_t kStride = 1550208ull;
    // 4 slots: slot 0 (XTX, 2 rows), slot 1 (Pro7, 5 rows), slot 2 (XTX, 2 rows), slot 3 (Pro7, 7 rows)
    // Total spilled: n_sp=2, R=12 (max safe case!). Total rows = 16 (Elastic-16!).
    w::SlotDescriptor slots[4]{
        {0u,  0u, 2u,  50000u,  8192u, 2048u, false},
        {1u,  2u, 5u, 400000u, 16384u, 1024u, true },
        {2u,  7u, 2u,  90000u,  8192u, 2048u, false},
        {3u,  9u, 7u, 900000u, 32768u, 4096u, true },
    };
    const auto plan = w::build_slotwise_plan(slots, 4u, kStride, true);
    CHECK(plan.mode == w::DispatchMode::SlotwisePro7Elastic16);
    CHECK(plan.xtx_elastic_cap == 16u);
    CHECK(plan.n_spilled_slots == 2u);
    CHECK(plan.n_spilled_rows == 12u);
    CHECK(plan.n_xtx_rows == 4u);
    CHECK(plan.total_rows == 16u);
    CHECK(plan.uses_single_slotwise_rpc);

    // Verify exact slot_row_map encoding & causal past_len progression.
    for (uint32_t j = 0u; j < 5u; ++j) {
        CHECK(plan.slot_row_map[j] == static_cast<int32_t>((1u << 4) | j));
        CHECK(w::decode_slot_id(plan.slot_row_map[j]) == 1u);
        CHECK(w::decode_row_in_slot(plan.slot_row_map[j]) == j);
        CHECK(plan.hdr.entries[j].slot_id == 1u);
        CHECK(plan.hdr.entries[j].past_len == 400000u + j);
        CHECK(plan.hdr.entries[j].hot_prefix_end == 16384u);
        CHECK(plan.hdr.entries[j].topk == 1024u);
    }
    for (uint32_t j = 0u; j < 7u; ++j) {
        const uint32_t r = 5u + j;
        CHECK(plan.slot_row_map[r] == static_cast<int32_t>((3u << 4) | j));
        CHECK(w::decode_slot_id(plan.slot_row_map[r]) == 3u);
        CHECK(w::decode_row_in_slot(plan.slot_row_map[r]) == j);
        CHECK(plan.hdr.entries[r].slot_id == 3u);
        CHECK(plan.hdr.entries[r].past_len == 900000u + j);
        CHECK(plan.hdr.entries[r].hot_prefix_end == 32768u);
        CHECK(plan.hdr.entries[r].topk == 4096u);
    }

    // Bit-exact pack/scatter roundtrip for full q_attn-sized rows (16*256 = 4096 uint16) and lse (16 float).
    constexpr uint32_t kAttnElems = ps::kQHeads * ps::kHeadDim; // 4096
    std::vector<uint16_t> flat_q(16u * kAttnElems);
    std::vector<uint16_t> packed_q(12u * kAttnElems, 0u);
    std::vector<uint16_t> flat_out(16u * kAttnElems);
    for (uint32_t row = 0u; row < 16u; ++row) {
        for (uint32_t c = 0u; c < kAttnElems; ++c) {
            flat_q[row * kAttnElems + c] = static_cast<uint16_t>((row << 12) ^ (c * 31u + 7u));
            flat_out[row * kAttnElems + c] = static_cast<uint16_t>(0xA500u ^ row); // XTX sentinel
        }
    }
    CHECK(w::pack_slotwise_rows(plan, slots, 4u, flat_q.data(), kAttnElems, packed_q.data()));
    // Verify packed order: first 5 rows from slot 1 (flat 2..6), next 7 rows from slot 3 (flat 9..15).
    for (uint32_t j = 0u; j < 5u; ++j) {
        CHECK(std::memcmp(&packed_q[j * kAttnElems], &flat_q[(2u + j) * kAttnElems],
                          kAttnElems * sizeof(uint16_t)) == 0);
    }
    for (uint32_t j = 0u; j < 7u; ++j) {
        CHECK(std::memcmp(&packed_q[(5u + j) * kAttnElems], &flat_q[(9u + j) * kAttnElems],
                          kAttnElems * sizeof(uint16_t)) == 0);
    }

    // Scatter back into flat_out and verify XTX rows (0,1,7,8) untouched while spilled rows match bit-exact.
    CHECK(w::scatter_slotwise_rows(plan, slots, 4u, packed_q.data(), kAttnElems, flat_out.data()));
    for (uint32_t row = 0u; row < 16u; ++row) {
        const bool is_spilled = (row >= 2u && row < 7u) || (row >= 9u && row < 16u);
        if (is_spilled) {
            CHECK(std::memcmp(&flat_out[row * kAttnElems], &flat_q[row * kAttnElems],
                              kAttnElems * sizeof(uint16_t)) == 0);
        } else {
            CHECK(flat_out[row * kAttnElems] == static_cast<uint16_t>(0xA500u ^ row));
        }
    }

    // LSE pack/scatter roundtrip (16 floats per row).
    std::vector<float> flat_lse(16u * ps::kQHeads);
    std::vector<float> packed_lse(12u * ps::kQHeads, -1.0f);
    std::vector<float> out_lse(16u * ps::kQHeads, 777.0f);
    for (size_t i = 0; i < flat_lse.size(); ++i) flat_lse[i] = static_cast<float>(i) * 0.125f - 10.0f;
    CHECK(w::pack_slotwise_rows(plan, slots, 4u, flat_lse.data(), ps::kQHeads, packed_lse.data()));
    CHECK(w::scatter_slotwise_rows(plan, slots, 4u, packed_lse.data(), ps::kQHeads, out_lse.data()));
    for (uint32_t row = 0u; row < 16u; ++row) {
        const bool is_spilled = (row >= 2u && row < 7u) || (row >= 9u && row < 16u);
        if (is_spilled) {
            CHECK(std::memcmp(&out_lse[row * ps::kQHeads], &flat_lse[row * ps::kQHeads],
                              ps::kQHeads * sizeof(float)) == 0);
        } else {
            CHECK(out_lse[row * ps::kQHeads] == 777.0f);
        }
    }

    // Edge case: row_in_slot = 15 (single spilled slot with 16 rows -> Elastic-12 fallback).
    w::SlotDescriptor one16{2u, 0u, 16u, 1000u, 0u, 2048u, true};
    const auto p16 = w::build_slotwise_plan(&one16, 1u, kStride);
    CHECK(p16.mode == w::DispatchMode::FallbackElastic12);
    CHECK(p16.xtx_elastic_cap == 12u);
    CHECK(w::encode_slot_row(3u, 15u) == 0x3F);
    CHECK(w::encode_slot_row(4u, 0u) == w::kInvalidSlotRow);
    CHECK(w::encode_slot_row(0u, 16u) == w::kInvalidSlotRow);
    CHECK(!w::is_valid_slot_row(-1));
    CHECK(!w::is_valid_slot_row(0x40));
    CHECK(w::is_valid_slot_row(0x3F));

    // Hash sensitivity: swapping two slot_row_map entries changes hash.
    int32_t alt_map[w::kMaxDecodeM]{};
    std::memcpy(alt_map, plan.slot_row_map, sizeof(alt_map));
    const int32_t tmp = alt_map[0];
    alt_map[0] = alt_map[11];
    alt_map[11] = tmp;
    CHECK(w::hash_slot_row_map(alt_map, 12u) != plan.slot_row_map_hash);
    CHECK(w::hash_slot_row_map(plan.slot_row_map, 11u) != plan.slot_row_map_hash);
}

static void test_cmd_and_hdr_validation_matrix() {
    constexpr uint64_t qsb = ps::Pro7ShmLayout::kQoSlabBytes;
    constexpr uint64_t asb = ps::Pro7ShmLayout::kAppendSlabBytes;
    constexpr uint64_t slot_b = ps::Pro7ShmLayout::kQoSlotBytes;
    constexpr uint64_t max_tok = 6201033ull;
    constexpr uint64_t stride = 1550208ull;

    // Valid DsaDecodeSlotwise R=1..12 accepted inside a single 140 KiB slot & last slot.
    for (uint32_t r = 1u; r <= 12u; ++r) {
        w::SlotDescriptor s{1u, 0u, r, 500000u, 16384u, 2048u, true};
        const auto plan = w::build_slotwise_plan(&s, 1u, stride);
        CHECK(plan.uses_single_slotwise_rpc);
        ps::Pro7CmdDesc cmd{};
        CHECK(w::build_slotwise_cmd(plan, 100u + r, 63ull * slot_b, 3u, 7u, 0u, 12345ull, cmd));
        CHECK(ps::validate_cmd(cmd, qsb, asb, max_tok, 4u, stride, 0u, 0ull));

        cmd.payload_offset = 0ull;
        ps::sign_cmd(cmd);
        CHECK(ps::validate_cmd(cmd, slot_b, asb, max_tok, 4u, stride, 0u, 0ull));
    }

    // Malformed command rejections (fail-closed).
    ps::Pro7CmdDesc bad{};
    bad.seq = 1u;
    bad.opcode = static_cast<uint16_t>(ps::Pro7Opcode::DsaDecodeSlotwise);
    bad.layer = 0u;
    bad.n_tokens = 12u;
    bad.payload_bytes = static_cast<uint32_t>(ps::slotwise_req_bytes(12u));
    bad.payload_offset = 0ull;
    ps::sign_cmd(bad);
    CHECK(ps::validate_cmd(bad, qsb, asb, max_tok, 4u, stride));

    // n_tokens = 0, 13
    for (uint32_t bad_r : {0u, 13u, 16u}) {
        auto c = bad;
        c.n_tokens = bad_r;
        c.payload_bytes = static_cast<uint32_t>(ps::slotwise_req_bytes(bad_r));
        ps::sign_cmd(c);
        CHECK(!ps::validate_cmd(c, qsb, asb, max_tok, 4u, stride));
    }
    // Bad layer (>= 8)
    {
        auto c = bad;
        c.layer = ps::kDsaLayers;
        ps::sign_cmd(c);
        CHECK(!ps::validate_cmd(c, qsb, asb, max_tok, 4u, stride));
    }
    // Short payload_bytes (missing 1 byte)
    {
        auto c = bad;
        c.payload_bytes -= 1u;
        ps::sign_cmd(c);
        CHECK(!ps::validate_cmd(c, qsb, asb, max_tok, 4u, stride));
    }
    // Unaligned payload_offset
    {
        auto c = bad;
        c.payload_offset = 32ull;
        ps::sign_cmd(c);
        CHECK(!ps::validate_cmd(c, qsb, asb, max_tok, 4u, stride));
    }
    // OOB payload_offset
    {
        auto c = bad;
        c.payload_offset = qsb - 64ull;
        ps::sign_cmd(c);
        CHECK(!ps::validate_cmd(c, qsb, asb, max_tok, 4u, stride));
    }
    // Corrupted checksum
    {
        auto c = bad;
        c.checksum ^= 1ull;
        CHECK(!ps::validate_cmd(c, qsb, asb, max_tok, 4u, stride));
    }
    // Unknown opcode 20 rejected
    {
        auto c = bad;
        c.opcode = 20u;
        ps::sign_cmd(c);
        CHECK(!ps::validate_cmd(c, qsb, asb, max_tok, 4u, stride));
    }

    // Malformed Pro7SlotwiseHdr rejections.
    ps::Pro7SlotwiseHdr hdr{};
    hdr.n_rows = 2u;
    hdr.entries[0] = {0u, 1000u, 100u, 2048u};
    hdr.entries[1] = {3u, 2000u, 200u, 4096u};
    CHECK(ps::validate_slotwise_hdr(hdr, 2u, 4u, stride));
    CHECK(!ps::validate_slotwise_hdr(hdr, 3u, 4u, stride)); // n_rows mismatch
    {
        auto h = hdr; h.reserved[1] = 1u;
        CHECK(!ps::validate_slotwise_hdr(h, 2u, 4u, stride));
    }
    {
        auto h = hdr; h.pad[11] = 1u;
        CHECK(!ps::validate_slotwise_hdr(h, 2u, 4u, stride));
    }
    {
        auto h = hdr; h.entries[1].slot_id = 4u;
        CHECK(!ps::validate_slotwise_hdr(h, 2u, 4u, stride));
    }
    {
        auto h = hdr; h.entries[0].past_len = static_cast<uint32_t>(stride + 1ull);
        CHECK(!ps::validate_slotwise_hdr(h, 2u, 4u, stride));
    }
    {
        auto h = hdr; h.entries[0].hot_prefix_end = 1001u;
        CHECK(!ps::validate_slotwise_hdr(h, 2u, 4u, stride));
    }
    {
        auto h = hdr; h.entries[0].topk = 0u;
        CHECK(!ps::validate_slotwise_hdr(h, 2u, 4u, stride));
    }
    {
        auto h = hdr; h.entries[0].topk = ps::kMaxTopK + 1u;
        CHECK(!ps::validate_slotwise_hdr(h, 2u, 4u, stride));
    }

    // Malformed SlotDescriptor rejections in build_slotwise_plan.
    {
        w::SlotDescriptor dup[2] = {{1u, 0u, 2u, 100u, 0u, 2048u, true},
                                    {1u, 2u, 2u, 100u, 0u, 2048u, true}};
        CHECK(w::build_slotwise_plan(dup, 2u, stride).mode == w::DispatchMode::Invalid);
    }
    {
        w::SlotDescriptor ovl[2] = {{0u, 0u, 3u, 100u, 0u, 2048u, true},
                                    {1u, 2u, 2u, 100u, 0u, 2048u, true}};
        CHECK(w::build_slotwise_plan(ovl, 2u, stride).mode == w::DispatchMode::Invalid);
    }
    {
        w::SlotDescriptor hot{0u, 0u, 1u, 100u, 101u, 2048u, true};
        CHECK(w::build_slotwise_plan(&hot, 1u, stride).mode == w::DispatchMode::Invalid);
    }
    {
        w::SlotDescriptor zero_sp{0u, 0u, 0u, 100u, 0u, 2048u, true};
        CHECK(w::build_slotwise_plan(&zero_sp, 1u, stride).mode == w::DispatchMode::Invalid);
    }
}

static void test_oculink_64k_preempt_scheduler() {
    // 1. Default OFF fails closed on unchunked > 256 KiB when P0 active.
    wd::OculinkDmaConfig off_cfg{};
    CHECK(!off_cfg.enabled);
    const auto off_rej = wd::plan_oculink_dma_transfer(off_cfg, 262145ull, true, false);
    CHECK(off_rej.status == wd::OculinkPlanStatus::RejectedUnchunkedUnderP0);

    // 2. Slice clamping to [64 KiB, 128 KiB].
    bool clamped = false;
    CHECK(wd::clamp_oculink_slice_bytes(4096u, &clamped) == 65536u && clamped);
    CHECK(wd::clamp_oculink_slice_bytes(65536u, &clamped) == 65536u && !clamped);
    CHECK(wd::clamp_oculink_slice_bytes(98304u, &clamped) == 98304u && !clamped);
    CHECK(wd::clamp_oculink_slice_bytes(131072u, &clamped) == 131072u && !clamped);
    CHECK(wd::clamp_oculink_slice_bytes(524288u, &clamped) == 131072u && clamped);

    // 3. Exact 64 KiB slice boundary coverage.
    wd::OculinkDmaConfig cfg{};
    cfg.enabled = true;
    cfg.slice_bytes = wd::kOculinkSliceStarBytes; // 65,536 B
    for (uint64_t total : {65535ull, 65536ull, 65537ull, 262144ull, 262145ull, 1048576ull, 4194304ull}) {
        const auto plan = wd::plan_oculink_dma_transfer(cfg, total, true, false);
        CHECK(plan.status == wd::OculinkPlanStatus::Ok);
        CHECK(plan.effective_slice_b == 65536u);
        uint64_t cursor = 0ull;
        for (const auto& sl : plan.slices) {
            CHECK(sl.offset_bytes == cursor);
            CHECK(sl.length_bytes > 0u && sl.length_bytes <= 65536u);
            cursor += sl.length_bytes;
        }
        CHECK(cursor == total);
        CHECK(plan.num_slices == (total + 65535ull) / 65536ull);
    }

    // 4. Hard reject unchunked bypass > 256 KiB while P0 active.
    const auto bypass_rej = wd::plan_oculink_dma_transfer(cfg, 262145ull, true, true);
    CHECK(bypass_rej.status == wd::OculinkPlanStatus::RejectedUnchunkedUnderP0);
    const auto bypass_ok = wd::plan_oculink_dma_transfer(cfg, 262144ull, true, true);
    CHECK(bypass_ok.status == wd::OculinkPlanStatus::Ok && bypass_ok.num_slices == 1u);

    // 5. Atomic p0_pending preemption between 64 KiB slices (mimics pro7_sidecar_main live loop).
    wd::OculinkDmaSliceScheduler sched(cfg);
    uint64_t seen_bytes = 0ull;
    uint32_t yields = 0u;
    uint32_t slice_idx = 0u;
    const uint64_t payload = 524288ull; // 8 x 64 KiB slices
    std::vector<uint8_t> src(payload), dst(payload, 0u);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);

    sched.set_p0_pending(false);
    const auto rep = sched.execute_preemptive(
        payload,
        wd::OculinkTransferKind::AppendKvChunk,
        [&](const wd::OculinkDmaSlice& sl) -> bool {
            std::memcpy(dst.data() + sl.offset_bytes, src.data() + sl.offset_bytes, sl.length_bytes);
            seen_bytes += sl.length_bytes;
            // Raise P0 pending after slices 1 and 4 -> immediate yield before slices 2 and 5.
            if (slice_idx == 1u || slice_idx == 4u) {
                sched.set_p0_pending(true);
            }
            ++slice_idx;
            return true;
        },
        [&]() {
            ++yields;
            sched.set_p0_pending(false);
        });
    CHECK(rep.status == wd::OculinkPlanStatus::Ok);
    CHECK(rep.completed);
    CHECK(rep.slices_total == 8u && rep.slices_sent == 8u);
    CHECK(rep.bytes_sent == payload && seen_bytes == payload);
    CHECK(rep.preemptions == 2u && yields == 2u);
    CHECK(std::memcmp(src.data(), dst.data(), src.size()) == 0);
}

int main() {
    test_abi_invariants();
    test_exhaustive_decision_matrix();
    test_pack_scatter_roundtrip_and_hash();
    test_cmd_and_hdr_validation_matrix();
    test_oculink_64k_preempt_scheduler();
    std::printf("test_w146_b_slotwise_pro7_and_64k_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
