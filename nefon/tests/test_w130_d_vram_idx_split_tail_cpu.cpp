// ============================================================================
// Wave-130-D: NEFON_B4_VRAM_IDX_SPLIT_TAIL (default "0")
// Standalone C++20 CPU ASan+UBSan Verification Suite (-UNDEBUG -Werror).
//
// Verifies:
//   [T1] settings_registry uniqueness (0 duplicates) & NEFON_B4_VRAM_IDX_SPLIT_TAIL="0".
//   [T2] Flag OFF (allow_split_tail=false): 100% identical CapExceeded behavior to 7330681.
//   [T3] Flag ON (allow_split_tail=true): live 4-Pi scenario [103K, 115K, 140K, 219K] @ cap=192512:
//        plan.eligible==true, split_tail_active==true, remapped_write_pos==-1 ONLY for
//        overflow rows, clamped slot_min_prior_rows <= 192512, exact VRAM & Host tail byte accounting.
//   [T4] Bounds-safety & straddling speculative verify step across vram_slot_cap - 1,
//        vram_slot_cap, vram_slot_cap + 1, pageable_slot_cap, pageable_slot_cap + 1 (fail-closed!),
//        plus watermark catchup clamping & straddling record_committed().
//   [T5] Partition-split CPU equivalence test: simulates GPU tile64 fast-path + row fallback across
//        t_end <= cap (100% VRAM), straddling t_beg < cap < t_end (both 64-aligned & unaligned cap!),
//        and t_beg >= cap (100% Host), proving bit-exact FP32 score & Top-K parity vs full Host-DDR5
//        reference scan (with poisoned opposite halves to prove zero wrong-tier reads!).
//   [T6] Graph-key & partition stability across 192,512 boundary (vram_idx_pool stays true -> true,
//        bucket 18 constant across 76K..262K, P*B <= 192 up to 2M, parse_signature opaque=0).
//   [T7] Static fail-closed audit of nemochonk_engine.cu (non-pkt fallback, decode path, telemetry).
// ============================================================================

#include "graph_any_order.hpp"
#include "nemochonk_w123_b4_spill_graphs.hpp"
#include "nemochonk_w128_a_pkt_indexer.hpp"
#include "nemochonk_w129_a_vram_idx_mtp_tau.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace w123  = hf::nemochonk::w123;
namespace w128a = hf::nemochonk::w128a;
namespace w129a = hf::nemochonk::w129a;

static void test_settings_registry_unique_and_default_off() {
    std::set<std::string_view> names;
    const hf::settings::Spec* found = nullptr;
    for (const auto& s : hf::settings::registry()) {
        const std::string_view nm(s.name);
        assert(names.insert(nm).second && "duplicate setting name in settings_registry.hpp");
        if (nm == "NEFON_B4_VRAM_IDX_SPLIT_TAIL") {
            found = &s;
        }
    }
    assert(found != nullptr && "NEFON_B4_VRAM_IDX_SPLIT_TAIL missing from settings_registry.hpp");
    assert(found->type == hf::settings::Type::Bool);
    assert(std::string_view(found->default_value) == "0" && "NEFON_B4_VRAM_IDX_SPLIT_TAIL MUST default to \"0\"");
    assert(!found->reserved);
    assert(hf::settings::validate({"NEFON_B4_VRAM_IDX_SPLIT_TAIL=0"}).ok());
    assert(hf::settings::validate({"NEFON_B4_VRAM_IDX_SPLIT_TAIL=1"}).ok());
    std::printf("[T1] settings_registry unique (%zu total, 0 duplicates), NEFON_B4_VRAM_IDX_SPLIT_TAIL default=\"0\" (Bool)\n",
                names.size());
}

struct StepPacketBuilder {
    static constexpr int kSlots   = 4;
    static constexpr int kHostCap = 2097152;
    static constexpr int kVramCap = 192512;
    static constexpr int kTopK    = 2048;

    int32_t gdp_slots[16]{};
    int32_t host_base[16]{};
    int32_t host_wp[16]{};
    int32_t rlens[16]{};
    int32_t rlast[16]{};
    int M = 0;

    void build(const std::array<int, 4>& suffix_lens, const std::array<int, 4>& dks, int host_cap = kHostCap) {
        M = 0;
        for (int s = 0; s < kSlots; ++s) {
            for (int k = 0; k <= dks[static_cast<size_t>(s)]; ++k) {
                gdp_slots[M] = s;
                host_base[M] = s * host_cap;
                rlast[M]     = suffix_lens[static_cast<size_t>(s)] + k;
                rlens[M]     = rlast[M] + 1;
                host_wp[M]   = host_base[M] + rlast[M];
                ++M;
            }
        }
    }

    w129a::B4VramIdxStepInput make_input(bool allow_split_tail, int vram_cap = kVramCap, int host_cap = kHostCap) const {
        w129a::B4VramIdxStepInput sin{};
        sin.pool_active         = true;
        sin.w49a_spilled_active = true;
        sin.disjoint_slot_mode  = true;
        sin.pkt_slab_mode       = true;
        sin.idx_int4            = true;
        sin.idx_row_bytes       = w129a::kB4VramIdxRowBytes;
        sin.pro7_would_dispatch = false;
        sin.M                   = M;
        sin.num_slots           = kSlots;
        sin.pageable_slot_cap   = host_cap;
        sin.vram_slot_cap       = vram_cap;
        sin.topk_cap            = kTopK;
        sin.gdp_slots           = gdp_slots;
        sin.slot_phys_base      = host_base;
        sin.write_pos           = host_wp;
        sin.row_lens            = rlens;
        sin.row_last_pos        = rlast;
        sin.allow_split_tail    = allow_split_tail;
        return sin;
    }
};

static void test_flag_off_identical_to_7330681_and_live_4pi_split_tail() {
    StepPacketBuilder pkt{};
    // Live 4-Pi production run: [103K, 115K, 140K, 219K] with K=2 drafts per slot (M=12)
    // and vram_slot_cap = 192,512!
    const std::array<int, 4> lens = {103000, 115000, 140000, 219000};
    const std::array<int, 4> dks  = {2, 2, 2, 2};
    pkt.build(lens, dks);
    assert(pkt.M == 12);

    // [T2] Flag OFF (allow_split_tail=false): MUST reject entire batch with CapExceeded (100% 7330681).
    const auto plan_off = w129a::evaluate_b4_vram_idx_step(pkt.make_input(/*allow_split_tail=*/false));
    assert(!plan_off.eligible);
    assert(plan_off.reject == w129a::B4VramIdxStepReject::CapExceeded);
    assert(!plan_off.split_tail_active);
    assert(plan_off.sparse_scan_bytes_per_layer == 0ULL);
    assert(plan_off.host_tail_scan_bytes_per_layer == 0ULL);

    // Also verify non-overflowing batch with allow_split_tail=false vs true produces identical plan!
    StepPacketBuilder pkt_fit{};
    pkt_fit.build({103000, 115000, 140000, 180000}, {2, 2, 2, 2});
    const auto pf_off = w129a::evaluate_b4_vram_idx_step(pkt_fit.make_input(false));
    const auto pf_on  = w129a::evaluate_b4_vram_idx_step(pkt_fit.make_input(true));
    assert(pf_off.eligible && pf_on.eligible);
    assert(!pf_off.split_tail_active && !pf_on.split_tail_active);
    assert(pf_off.sparse_scan_bytes_per_layer == pf_on.sparse_scan_bytes_per_layer);
    assert(pf_off.host_tail_scan_bytes_per_layer == 0ULL && pf_on.host_tail_scan_bytes_per_layer == 0ULL);
    for (int r = 0; r < pkt_fit.M; ++r) {
        assert(pf_off.remapped_slot_phys_base[static_cast<size_t>(r)] == pf_on.remapped_slot_phys_base[static_cast<size_t>(r)]);
        assert(pf_off.remapped_write_pos[static_cast<size_t>(r)] == pf_on.remapped_write_pos[static_cast<size_t>(r)]);
    }
    std::puts("[T2] Flag OFF (allow_split_tail=false) reproduces exact 7330681 CapExceeded & below-cap parity");

    // [T3] Flag ON (allow_split_tail=true) on [103K, 115K, 140K, 219K] @ cap=192512:
    const auto plan_on = w129a::evaluate_b4_vram_idx_step(pkt.make_input(/*allow_split_tail=*/true));
    assert(plan_on.eligible);
    assert(plan_on.reject == w129a::B4VramIdxStepReject::None);
    assert(plan_on.split_tail_active);
    assert(plan_on.slot_mask == 0xFu);

    constexpr int kVramCap = StepPacketBuilder::kVramCap;
    constexpr int kTotalVramRows = 4 * kVramCap;
    for (int r = 0; r < pkt.M; ++r) {
        const int s = pkt.gdp_slots[r];
        assert(plan_on.remapped_slot_phys_base[static_cast<size_t>(r)] == s * kVramCap);
        const int wp = plan_on.remapped_write_pos[static_cast<size_t>(r)];
        if (s < 3) {
            assert(wp == s * kVramCap + pkt.rlast[r]);
            assert(wp >= 0 && wp < kTotalVramRows);
        } else {
            // Slot 3 rows (219000, 219001, 219002 >= 192512) MUST skip VRAM write (-1)!
            assert(wp == -1);
        }
    }

    // slot_min_prior_rows clamped <= 192,512!
    assert(plan_on.slot_min_prior_rows[0] == 103000);
    assert(plan_on.slot_min_prior_rows[1] == 115000);
    assert(plan_on.slot_min_prior_rows[2] == 140000);
    assert(plan_on.slot_min_prior_rows[3] == kVramCap);

    // Exact byte accounting & conservation:
    const uint64_t expected_vram_rows = uint64_t(103003 + 115003 + 140003 + kVramCap);
    const uint64_t expected_tail_rows = uint64_t(219003 - kVramCap);
    assert(plan_on.sparse_scan_bytes_per_layer == expected_vram_rows * w129a::kB4VramIdxRowBytes);
    assert(plan_on.host_tail_scan_bytes_per_layer == expected_tail_rows * w129a::kB4VramIdxRowBytes);
    const uint64_t total_rows = uint64_t(103003 + 115003 + 140003 + 219003);
    assert(plan_on.sparse_scan_bytes_per_layer + plan_on.host_tail_scan_bytes_per_layer ==
           total_rows * w129a::kB4VramIdxRowBytes);

    const double vram_pct = 100.0 * double(expected_vram_rows) / double(total_rows);
    std::printf("[T3] Live 4-Pi [103K,115K,140K,219K] @ cap=192512: eligible=1 split_tail=1 vram=%.2f%% (%llu rows) host_tail=%llu rows\n",
                vram_pct,
                static_cast<unsigned long long>(expected_vram_rows),
                static_cast<unsigned long long>(expected_tail_rows));
}

static void test_bounds_safety_and_straddling_watermark() {
    constexpr int kVramCap = StepPacketBuilder::kVramCap; // 192,512
    constexpr int kHostCap = StepPacketBuilder::kHostCap; // 2,097,152
    constexpr int kTotalVramRows = 4 * kVramCap;

    // 1. Exact boundary sweep on Slot 3 (single-token steps, dk=0):
    //    row_len in {cap-1, cap, cap+1, host_cap, host_cap+1}.
    struct Case {
        int row_len;
        bool expect_eligible;
        bool expect_split_tail;
        bool expect_vram_write;
    };
    const Case cases[] = {
        {kVramCap - 1, true,  false, true},   // rlast = cap - 2 < cap
        {kVramCap,     true,  false, true},   // rlast = cap - 1 < cap (last valid VRAM slot row!)
        {kVramCap + 1, true,  true,  false},  // rlast = cap >= cap -> remapped_write_pos == -1!
        {kHostCap,     true,  true,  false},  // rlast = host_cap - 1 -> max legal Host row!
        {kHostCap + 1, false, false, false},  // > pageable_slot_cap -> MUST fail-closed CapExceeded!
    };
    for (const auto& c : cases) {
        StepPacketBuilder pkt{};
        pkt.build({50000, 60000, 70000, c.row_len - 1}, {0, 0, 0, 0});
        const auto plan = w129a::evaluate_b4_vram_idx_step(pkt.make_input(/*allow_split_tail=*/true));
        assert(plan.eligible == c.expect_eligible);
        assert(plan.split_tail_active == c.expect_split_tail);
        if (!c.expect_eligible) {
            assert(plan.reject == w129a::B4VramIdxStepReject::CapExceeded);
        } else {
            assert(plan.reject == w129a::B4VramIdxStepReject::None);
            const int wp3 = plan.remapped_write_pos[3];
            if (c.expect_vram_write) {
                assert(wp3 == 3 * kVramCap + (c.row_len - 1));
                assert(wp3 >= 0 && wp3 < kTotalVramRows);
            } else {
                assert(wp3 == -1);
            }
            assert(plan.slot_min_prior_rows[3] <= kVramCap);
        }
    }

    // 2. Straddling speculative verify step: Slot 3 starts at suffix_len = cap - 1 with dk = 2!
    //    Rows for Slot 3: rlast = {cap-1, cap, cap+1} (row_lens = {cap, cap+1, cap+2}).
    StepPacketBuilder straddle{};
    straddle.build({100000, 110000, 120000, kVramCap - 1}, {1, 1, 1, 2});
    const auto sp = w129a::evaluate_b4_vram_idx_step(straddle.make_input(/*allow_split_tail=*/true));
    assert(sp.eligible && sp.split_tail_active);
    // Slot 3 rows are indices 6, 7, 8:
    assert(straddle.gdp_slots[6] == 3 && straddle.rlast[6] == kVramCap - 1);
    assert(straddle.gdp_slots[7] == 3 && straddle.rlast[7] == kVramCap);
    assert(straddle.gdp_slots[8] == 3 && straddle.rlast[8] == kVramCap + 1);
    assert(sp.remapped_write_pos[6] == 3 * kVramCap + (kVramCap - 1)); // row cap-1 STILL written to VRAM!
    assert(sp.remapped_write_pos[7] == -1);                            // row cap skipped in VRAM!
    assert(sp.remapped_write_pos[8] == -1);                            // row cap+1 skipped in VRAM!
    assert(sp.slot_min_prior_rows[3] == kVramCap - 1);

    // 3. Watermark tracker: straddling commit + catchup clamping for > vram_slot_cap!
    w129a::B4VramIdxWatermarkTracker tr{};
    tr.reset(kVramCap, 4);
    tr.record_synced(3, kVramCap - 1);
    int cb = 0, ce = 0;
    assert(!tr.compute_catchup_range(3, sp.slot_min_prior_rows[3], cb, ce)); // already synced to cap-1
    // Commit 2 tokens (row cap-1 in VRAM + row cap on Host): watermark MUST advance to kVramCap!
    tr.record_committed(3, kVramCap - 1, 2);
    assert(tr.valid_rows[3] == kVramCap);
    // Next step at suffix_len = cap + 1 (219,000 later): ZERO catchup needed!
    assert(!tr.compute_catchup_range(3, kVramCap, cb, ce));
    assert(!tr.compute_catchup_range(3, 219000, cb, ce));
    // Further commits strictly above cap keep watermark pinned at kVramCap!
    tr.record_committed(3, 219000, 3);
    assert(tr.valid_rows[3] == kVramCap);

    // If Slot 3 is invalidated (e.g., W122 restore of 219K prefix or reset) with valid_rows=0,
    // compute_catchup_range(3, 219000) MUST return [0, kVramCap) and NEVER fail or exceed kVramCap!
    tr.invalidate_slot(3, 0);
    assert(tr.valid_rows[3] == 0);
    assert(tr.compute_catchup_range(3, 219000, cb, ce));
    assert(cb == 0 && ce == kVramCap);
    tr.record_synced(3, ce);
    assert(tr.valid_rows[3] == kVramCap);
    assert(!tr.compute_catchup_range(3, 219000, cb, ce));

    // Also verify partial catchup (e.g., valid_rows = 100000, slot jumps to 250000 -> [100000, 192512)).
    tr.invalidate_slot(3, 100000);
    assert(tr.compute_catchup_range(3, 250000, cb, ce));
    assert(cb == 100000 && ce == kVramCap);

    // Invalidate at pos > cap MUST NOT disturb [0..cap) validity!
    tr.record_synced(3, kVramCap);
    tr.invalidate_slot(3, 210000);
    assert(tr.valid_rows[3] == kVramCap);

    // Sync range starting past cap when already valid up to cap is a 0-byte no-op (never OOB!).
    int sb = 0, se = 0;
    assert(!tr.compute_sync_range(3, 210000, 220000, sb, se));

    std::puts("[T4] Bounds-safety (cap-1, cap, cap+1, host_cap, host_cap+1 fail-closed) + straddling commit + catchup clamping verified");
}

// ============================================================================
// [T5] Bit-Exact Partition-Split CPU Equivalence Test
//   - Encodes real 72 B INT4-128 rows (64 B packed nibbles + 8 B FP16 group scales)
//     into SEPARATE VRAM [0..vram_cap) and Host [0..host_cap) slabs!
//   - Poisons Host [0..vram_cap) in the hybrid scan with 0xFF garbage so ANY accidental
//     Host read below vram_cap immediately produces wrong scores and fails!
//   - Executes exact GPU tile64 fast-path (classify_split_tail_tile64) + row fallback
//     (resolve_split_tail_row_ptr) + per-partition Top-K + merge_fast_kernel<true>,
//     comparing scores & canonical Top-K (K=2048) bit-for-bit against a clean full
//     Host-DDR5 reference scan!
// ============================================================================

static float fp16_bits_to_f32_ref(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

static void encode_i4_row(uint8_t* dst, int slot, int tok) noexcept {
    // 64 bytes of packed 4-bit nibbles (32 lanes x 4 nibbles)
    uint32_t st = static_cast<uint32_t>(slot * 2654435761u) ^ static_cast<uint32_t>(tok * 2246822519u) ^ 0x9E3779B9u;
    for (int i = 0; i < 64; ++i) {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        dst[i] = static_cast<uint8_t>(st & 0xFFu);
    }
    // 4 FP16 group scales (power-of-two exact values in {0.25, 0.5, 1.0, 2.0})
    static constexpr uint16_t kScales[4] = {0x3400u, 0x3800u, 0x3C00u, 0x4000u};
    for (int g = 0; g < 4; ++g) {
        const uint16_t sc = kScales[(static_cast<unsigned>(slot + tok + g)) & 3u];
        std::memcpy(dst + 64 + g * 2, &sc, sizeof(uint16_t));
    }
}

static float score_i4_row_exact(
    const uint8_t* row72,
    const std::array<float, 4 * 128>& q,
    const std::array<float, 4>& w) noexcept
{
    // Exact mirror of dsa_idx_stream_decode_i4_fast_kernel FP32 dequant + warp reduce + ReLU weighted sum.
    float head_dot[4]{};
    for (int h = 0; h < 4; ++h) {
        float lane_acc[32]{};
        for (int lane = 0; lane < 32; ++lane) {
            uint16_t packed = 0, h_sc = 0;
            std::memcpy(&packed, row72 + lane * 2, sizeof(uint16_t));
            std::memcpy(&h_sc, row72 + 64 + (lane >> 3) * 2, sizeof(uint16_t));
            const float g_sc = fp16_bits_to_f32_ref(h_sc);
            const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
            const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
            const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
            const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;
            const int d0 = h * 128 + lane * 4;
            lane_acc[lane] = std::fma(q[static_cast<size_t>(d0 + 0)], k0,
                             std::fma(q[static_cast<size_t>(d0 + 1)], k1,
                             std::fma(q[static_cast<size_t>(d0 + 2)], k2,
                                      q[static_cast<size_t>(d0 + 3)] * k3)));
        }
        for (int s = 16; s > 0; s >>= 1) {
            for (int lane = 0; lane < s; ++lane) lane_acc[lane] += lane_acc[lane + s];
        }
        head_dot[h] = std::max(0.0f, lane_acc[0]);
    }
    return std::fma(w[0], head_dot[0],
           std::fma(w[1], head_dot[1],
           std::fma(w[2], head_dot[2],
                    w[3] * head_dot[3])));
}

static uint32_t f32_to_sortable_u32_ref(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    return bits ^ ((bits >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

using ScorePair = std::pair<uint32_t, int32_t>; // (sortable_score DESC, -tok_id DESC => tok_id ASC)

static void run_split_tail_partition_equiv_case(
    int B,
    const int* slot_ids,
    const int* slot_dks,
    const int* slot_past0,
    int vram_cap,
    int host_cap,
    int P,
    int topk)
{
    constexpr size_t kRowB = w129a::kB4VramIdxRowBytes;
    constexpr int kTotalSlots = 4;

    // 1. Populate authoritative Host-DDR5 slab [4 * host_cap] and split-tail VRAM slab [4 * vram_cap],
    //    plus a poisoned-prefix Host slab where [0..vram_cap) is filled with 0xFF!
    std::vector<uint8_t> host_ref_slab(static_cast<size_t>(kTotalSlots * host_cap) * kRowB, 0x55u);
    std::vector<uint8_t> vram_slab(static_cast<size_t>(kTotalSlots * vram_cap) * kRowB, 0xAAu);
    std::vector<uint8_t> host_hybrid_slab;

    int32_t row_off[8]{};
    int32_t gdp_slots[16]{}, host_base[16]{}, host_wp[16]{}, rlens[16]{}, rlast[16]{};
    int M = 0;
    for (int b = 0; b < B; ++b) {
        row_off[b] = M;
        const int s = slot_ids[b];
        const int m_slot = slot_dks[b] + 1;
        const int max_seq = slot_past0[b] + m_slot;
        assert(max_seq <= host_cap);
        for (int t = 0; t < max_seq; ++t) {
            uint8_t* hr = host_ref_slab.data() + static_cast<size_t>(s * host_cap + t) * kRowB;
            encode_i4_row(hr, s, t);
            if (t < vram_cap) {
                uint8_t* vr = vram_slab.data() + static_cast<size_t>(s * vram_cap + t) * kRowB;
                std::memcpy(vr, hr, kRowB);
            }
        }
        for (int r = 0; r < m_slot; ++r, ++M) {
            gdp_slots[M] = s;
            host_base[M] = s * host_cap;
            rlast[M]     = slot_past0[b] + r;
            rlens[M]     = rlast[M] + 1;
            host_wp[M]   = host_base[M] + rlast[M];
        }
    }
    // Clone host_ref_slab and poison [0..vram_cap) in every slot to prove hybrid scan NEVER reads Host < vram_cap!
    host_hybrid_slab = host_ref_slab;
    for (int s = 0; s < kTotalSlots; ++s) {
        std::memset(host_hybrid_slab.data() + static_cast<size_t>(s * host_cap) * kRowB,
                    0xFF, static_cast<size_t>(vram_cap) * kRowB);
    }

    // 2. Plan the step with evaluate_b4_vram_idx_step(allow_split_tail=true) and verify remapping!
    w129a::B4VramIdxStepInput sin{};
    sin.pool_active         = true;
    sin.w49a_spilled_active = true;
    sin.disjoint_slot_mode  = true;
    sin.pkt_slab_mode       = true;
    sin.idx_int4            = true;
    sin.idx_row_bytes       = kRowB;
    sin.pro7_would_dispatch = false;
    sin.M                   = M;
    sin.num_slots           = kTotalSlots;
    sin.pageable_slot_cap   = host_cap;
    sin.vram_slot_cap       = vram_cap;
    sin.topk_cap            = topk;
    sin.gdp_slots           = gdp_slots;
    sin.slot_phys_base      = host_base;
    sin.write_pos           = host_wp;
    sin.row_lens            = rlens;
    sin.row_last_pos        = rlast;
    sin.allow_split_tail    = true;
    const auto plan = w129a::evaluate_b4_vram_idx_step(sin);
    assert(plan.eligible);

    // 3. Deterministic queries [M][4*128] & weights [M][4].
    std::vector<std::array<float, 4 * 128>> qs(static_cast<size_t>(M));
    std::vector<std::array<float, 4>> ws(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < 4 * 128; ++i) {
            qs[static_cast<size_t>(m)][static_cast<size_t>(i)] =
                static_cast<float>(((m * 37 + i * 13) % 19) - 9) * 0.125f;
        }
        ws[static_cast<size_t>(m)] = {0.75f, -0.50f, 1.25f, 0.25f};
    }

    // 4. Simulate GPU dsa_idx_stream_decode_i4_fast_kernel<..., PKT_SLOT_GROUP=true> with split-tail!
    const size_t stride_k = static_cast<size_t>(topk);
    const size_t cta_stride = static_cast<size_t>(M + 1) * stride_k;
    std::vector<uint32_t> all_k(static_cast<size_t>(P) * cta_stride, 0u);
    std::vector<int32_t>  all_j(static_cast<size_t>(P) * cta_stride, -1);

    int saw_vram_only_part = 0;
    int saw_host_only_part = 0;
    int saw_straddle_part  = 0;
    int saw_straddle_tile  = 0;

    for (int b = 0; b < B; ++b) {
        const int ro = row_off[b];
        const int ro_next = (b + 1 < B) ? row_off[b + 1] : M;
        const int m_slot = ro_next - ro;
        const int eff_past = rlast[ro];
        const int max_seq = eff_past + m_slot;
        if (max_seq <= topk) continue;

        const uint8_t* vram_slot_ptr =
            vram_slab.data() + static_cast<size_t>(plan.remapped_slot_phys_base[static_cast<size_t>(ro)]) * kRowB;
        const uint8_t* host_slot_ptr =
            host_hybrid_slab.data() + static_cast<size_t>(host_base[ro]) * kRowB;

        const int tot_t = (max_seq + 63) >> 6;
        const int fast_per_p = w128a::pkt_compute_per_p_tile64(max_seq, topk, P);

        for (int p = 0; p < P; ++p) {
            const int t_begin = static_cast<int>((static_cast<int64_t>(tot_t) * p) / P);
            const int t_end   = static_cast<int>((static_cast<int64_t>(tot_t) * (p + 1)) / P);
            if (t_begin < t_end) {
                const int tok_beg = t_begin << 6;
                const int tok_end = std::min(max_seq, t_end << 6);
                if (tok_end <= vram_cap) ++saw_vram_only_part;
                else if (tok_beg >= vram_cap) ++saw_host_only_part;
                else ++saw_straddle_part;
            }

            std::vector<std::vector<ScorePair>> kept(static_cast<size_t>(m_slot));
            for (int wt = t_begin; wt < t_end; ++wt) {
                const int tok_lo = wt << 6;
                const int valid = std::min(64, std::max(0, max_seq - tok_lo));
                const auto zone = w129a::classify_split_tail_tile64(tok_lo, max_seq, vram_cap);
                if (tok_lo < vram_cap && tok_lo + 64 > vram_cap && tok_lo + 64 <= max_seq) {
                    assert(zone == w129a::SplitTailTileZone::RowFallback);
                    ++saw_straddle_tile;
                }
                for (int lr = 0; lr < valid; ++lr) {
                    const int j = tok_lo + lr;
                    const uint8_t* k_row = nullptr;
                    if (zone == w129a::SplitTailTileZone::VramFastTile64) {
                        assert(j < vram_cap);
                        k_row = vram_slot_ptr + static_cast<size_t>(j) * kRowB;
                    } else if (zone == w129a::SplitTailTileZone::HostFastTile64) {
                        assert(j >= vram_cap);
                        k_row = host_slot_ptr + static_cast<size_t>(j) * kRowB;
                    } else {
                        k_row = w129a::resolve_split_tail_row_ptr(j, vram_slot_ptr, host_slot_ptr, vram_cap, kRowB);
                    }
                    for (int r = 0; r < m_slot; ++r) {
                        const int seq_len_r = eff_past + r + 1;
                        if (seq_len_r > topk && j < seq_len_r) {
                            const float sc = score_i4_row_exact(
                                k_row, qs[static_cast<size_t>(ro + r)], ws[static_cast<size_t>(ro + r)]);
                            kept[static_cast<size_t>(r)].emplace_back(f32_to_sortable_u32_ref(sc), -j);
                        }
                    }
                }
            }

            const size_t cta_off = static_cast<size_t>(p) * cta_stride;
            for (int r = 0; r < m_slot; ++r) {
                const int seq_len_r = eff_past + r + 1;
                if (seq_len_r <= topk) continue;
                auto& v = kept[static_cast<size_t>(r)];
                if (static_cast<int>(v.size()) > topk) {
                    std::nth_element(v.begin(), v.begin() + topk, v.end(), std::greater<ScorePair>());
                    v.resize(static_cast<size_t>(topk));
                }
                const int kc = static_cast<int>(v.size());
                assert(kc <= fast_per_p);
                const size_t dst = cta_off + static_cast<size_t>(ro + r) * stride_k;
                for (int i = 0; i < kc; ++i) {
                    all_k[dst + static_cast<size_t>(i)] = v[static_cast<size_t>(i)].first;
                    all_j[dst + static_cast<size_t>(i)] = -v[static_cast<size_t>(i)].second;
                }
            }
        }
    }

    // 5. Simulate merge_fast_kernel<true> and assert BIT-EXACT Top-K parity vs full Host-DDR5 reference!
    for (int m = 0; m < M; ++m) {
        const int seq_len = rlast[m] + 1;
        if (seq_len <= topk) continue;
        const int merge_max_seq = w128a::pkt_slot_max_seq_for_row(m, B, M, row_off, rlast);
        const int merge_per_p = w128a::pkt_compute_per_p_tile64(merge_max_seq, topk, P);

        std::vector<ScorePair> merged;
        if (P == 1) {
            const size_t base_off = static_cast<size_t>(m) * stride_k;
            for (int i = 0; i < topk; ++i) {
                const int32_t j = all_j[base_off + static_cast<size_t>(i)];
                if (j >= 0) merged.emplace_back(all_k[base_off + static_cast<size_t>(i)], -j);
            }
        } else {
            for (int p = 0; p < P; ++p) {
                const size_t base_off = static_cast<size_t>(p) * cta_stride + static_cast<size_t>(m) * stride_k;
                for (int i = 0; i < merge_per_p; ++i) {
                    const int32_t j = all_j[base_off + static_cast<size_t>(i)];
                    if (j >= 0) merged.emplace_back(all_k[base_off + static_cast<size_t>(i)], -j);
                }
            }
        }
        if (static_cast<int>(merged.size()) > topk) {
            std::nth_element(merged.begin(), merged.begin() + topk, merged.end(), std::greater<ScorePair>());
            merged.resize(static_cast<size_t>(topk));
        }
        std::sort(merged.begin(), merged.end(), std::greater<ScorePair>());
        assert(static_cast<int>(merged.size()) == topk);

        // Clean full Host-DDR5 reference scan:
        const uint8_t* ref_slot_ptr = host_ref_slab.data() + static_cast<size_t>(host_base[m]) * kRowB;
        std::vector<ScorePair> ref;
        ref.reserve(static_cast<size_t>(seq_len));
        for (int j = 0; j < seq_len; ++j) {
            const float sc = score_i4_row_exact(
                ref_slot_ptr + static_cast<size_t>(j) * kRowB,
                qs[static_cast<size_t>(m)], ws[static_cast<size_t>(m)]);
            ref.emplace_back(f32_to_sortable_u32_ref(sc), -j);
        }
        std::partial_sort(ref.begin(), ref.begin() + topk, ref.end(), std::greater<ScorePair>());
        ref.resize(static_cast<size_t>(topk));
        assert(merged == ref && "Split-tail Top-K MUST match full Host-DDR5 reference BIT-FOR-BIT!");
    }

    // Confirm we actually exercised all 3 partition regimes when any slot overflowed!
    bool any_ovf = false;
    for (int b = 0; b < B; ++b) {
        if (slot_past0[b] + slot_dks[b] + 1 > vram_cap) any_ovf = true;
    }
    if (any_ovf && P >= 4) {
        assert(saw_vram_only_part > 0);
        assert(saw_host_only_part > 0 || saw_straddle_part > 0);
    }
    if ((vram_cap & 63) != 0 && any_ovf) {
        assert(saw_straddle_tile > 0);
    }
}

static void test_partition_split_cpu_equivalence() {
    // 1. 64-aligned vram_cap = 1024 (models 192,512 = 3008*64), host_cap = 2048, topk = 64:
    //    B=4 with 1 overflowing slot, 2 overflowing slots, all 4 overflowing, and straddling cap-1..cap+2!
    const int slots4[4] = {2, 0, 3, 1};
    const int dks_a[4]  = {2, 2, 2, 2};
    const int p_1ovf[4] = {500, 700, 900, 1450};        // 1 slot > 1024
    const int p_2ovf[4] = {1023, 600, 1500, 1024};      // slot 0 straddles 1023..1025, slot 2&3 > 1024!
    const int p_4ovf[4] = {1100, 1300, 1600, 1950};     // all 4 > 1024
    for (int P : {1, 3, 7, 16, 48}) {
        run_split_tail_partition_equiv_case(4, slots4, dks_a, p_1ovf, 1024, 2048, P, 64);
        run_split_tail_partition_equiv_case(4, slots4, dks_a, p_2ovf, 1024, 2048, P, 64);
        run_split_tail_partition_equiv_case(4, slots4, dks_a, p_4ovf, 1024, 2048, P, 64);
    }

    // 2. Non-64-aligned vram_cap = 1000 (forces a straddling 64-row tile [960..1024) -> RowFallback!)
    //    with ragged B=4 (dk = {4, 3, 1, 0}) and B=3 (dk = {3, 2, 1}) and B=2 (dk = {4, 2})!
    const int dks_rag4[4] = {4, 3, 1, 0};
    const int p_unaligned[4] = {998, 500, 1400, 1000};
    for (int P : {1, 5, 13, 32}) {
        run_split_tail_partition_equiv_case(4, slots4, dks_rag4, p_unaligned, 1000, 2048, P, 64);
    }
    const int slots3[3] = {1, 3, 0};
    const int dks_rag3[3] = {3, 2, 1};
    const int p_b3[3] = {999, 1350, 750};
    for (int P : {1, 7, 16}) {
        run_split_tail_partition_equiv_case(3, slots3, dks_rag3, p_b3, 1000, 2048, P, 64);
    }

    // 3. Real production topk = 2048 with vram_cap = 4096 (4K-aligned), host_cap = 8192:
    const int p_prod_k[4] = {2500, 3200, 4095, 5600}; // Slot 2 straddles 4095..4097, Slot 3 = 5600!
    for (int P : {1, 7, 16, 48}) {
        run_split_tail_partition_equiv_case(4, slots4, dks_a, p_prod_k, 4096, 8192, P, 2048);
    }

    std::puts("[T5] Partition-split CPU equivalence (t_end<=cap, straddling t_beg<cap<t_end, t_beg>=cap, aligned & unaligned, K=64 & K=2048) 100% BIT-EXACT");
}

static void test_graph_key_stability_and_signature_opaque_zero() {
    constexpr int kVramCap = 192512;
    constexpr int kHostCap = 2097152;
    constexpr size_t kScoresBuf = 16ULL << 20;

    auto make_key = [&](int max_len, bool allow_split_tail) -> w123::B4SpillGraphKeyExt {
        StepPacketBuilder pkt{};
        pkt.build({103000, 115000, 140000, max_len - 1}, {0, 0, 0, 0});
        const auto plan = w129a::evaluate_b4_vram_idx_step(pkt.make_input(allow_split_tail, kVramCap, kHostCap));
        w123::B4SpillGraphKeyExt ext{};
        ext.tier_spilled      = true;
        ext.phys_stride       = kHostCap;
        ext.active_len_bucket = w123::b4_active_len_bucket_for_tier(max_len, /*tier_spilled=*/true, /*churn_fix=*/true);
        ext.active_slot_mask  = 0xFu;
        ext.vram_idx_pool     = plan.eligible;
        return ext;
    };

    // Flag ON: crossing 192,512 produces the EXACT SAME graph key across 180K -> 192512 -> 192513 -> 219263 -> 262143!
    const auto k_180k = make_key(180000, true);
    const auto k_cap  = make_key(192512, true);
    const auto k_cap1 = make_key(192513, true);
    const auto k_219k = make_key(219263, true);
    const auto k_262k = make_key(262143, true);
    assert(k_180k.vram_idx_pool && k_180k.active_len_bucket == 18);
    assert(k_180k == k_cap);
    assert(k_180k == k_cap1);
    assert(k_180k == k_219k);
    assert(k_180k == k_262k);

    // Even into bucket 19 (262,144 .. 524,287) and up to 2M, vram_idx_pool stays TRUE (never flips to false!).
    const auto k_300k = make_key(300000, true);
    const auto k_2m   = make_key(kHostCap, true);
    assert(k_300k.vram_idx_pool && k_300k.active_len_bucket == 19);
    assert(k_2m.vram_idx_pool);

    // Contrast with Flag OFF: crossing 192,512 FLIPS vram_idx_pool true -> false (doubling live graph keys!).
    const auto k_off_below = make_key(192512, false);
    const auto k_off_above = make_key(192513, false);
    assert(k_off_below.vram_idx_pool && !k_off_above.vram_idx_pool);
    assert(!(k_off_below == k_off_above));

    // Verify P * B <= 192 invariant & partition stability across 180K..2M with idx_is_vram = true!
    for (int B : {2, 3, 4}) {
        const int M = B * 3;
        int p_bkt18_lo = w128a::compute_pkt_indexer_partitions(
            kScoresBuf, M, B, 2048, kHostCap, /*active_len_grid=*/true, /*bucket_upper=*/262144,
            /*idx_is_vram=*/true, /*pcie_min_ctas=*/48);
        int p_2m = w128a::compute_pkt_indexer_partitions(
            kScoresBuf, M, B, 2048, kHostCap, /*active_len_grid=*/true, /*bucket_upper=*/kHostCap,
            /*idx_is_vram=*/true, /*pcie_min_ctas=*/48);
        assert(p_bkt18_lo >= 8 && p_bkt18_lo * B <= hf::nemochonk::kStreamIndexMaxDecodeP);
        assert(p_2m >= 8 && p_2m * B <= hf::nemochonk::kStreamIndexMaxDecodeP);
        assert(p_bkt18_lo == p_2m); // Saturated at 192/B across both 256K and 2M!
    }

    // Verify any_order parse_signature opaque=0 & uses_globals=0 for updated W128-C+W130-D kernels!
    const char* sigs[] = {
        "void hf::nemochonk::dsa_idx_stream_decode_i4_fast_kernel<1, 2048, true, true>("
            "float const*, float const*, unsigned char const*, unsigned int*, int*, "
            "int, int, int, int const*, int const*, bool, unsigned char const*, int, int, int, "
            "int const*, int const*, int const*, int, float const*, unsigned short*, "
            "hf::nemochonk::Sid64LayerCtrl*, int, int const*, unsigned long, int const*, int const*)",
        "void hf::nemochonk::dsa_idx_stream_decode_i4_fast_kernel<3, 640, true, true>("
            "float const*, float const*, unsigned char const*, unsigned int*, int*, "
            "int, int, int, int const*, int const*, bool, unsigned char const*, int, int, int, "
            "int const*, int const*, int const*, int, float const*, unsigned short*, "
            "hf::nemochonk::Sid64LayerCtrl*, int, int const*, unsigned long, int const*, int const*)",
        "void hf::nemochonk::dsa_idx_stream_decode_i4_fast_kernel<4, 512, true, true>("
            "float const*, float const*, unsigned char const*, unsigned int*, int*, "
            "int, int, int, int const*, int const*, bool, unsigned char const*, int, int, int, "
            "int const*, int const*, int const*, int, float const*, unsigned short*, "
            "hf::nemochonk::Sid64LayerCtrl*, int, int const*, unsigned long, int const*, int const*)",
        "void hf::nemochonk::dsa_idx_stream_decode_i4_fast_kernel<5, 384, false, true>("
            "float const*, float const*, unsigned char const*, unsigned int*, int*, "
            "int, int, int, int const*, int const*, bool, unsigned char const*, int, int, int, "
            "int const*, int const*, int const*, int, float const*, unsigned short*, "
            "hf::nemochonk::Sid64LayerCtrl*, int, int const*, unsigned long, int const*, int const*)",
    };
    for (const char* dem : sigs) {
        const auto s = hf::any_order::parse_signature(dem);
        assert(!s.opaque && !s.uses_globals && hf::any_order::is_known_mtp_kernel(dem));
    }

    std::puts("[T6] Graph-key stability across 192,512 (vram_idx_pool true->true, bucket 18 unchanged, P*B<=192 to 2M, opaque=0) verified");
}

static void test_static_engine_wiring_audit() {
    const std::filesystem::path here(__FILE__);
    const std::filesystem::path eng = here.parent_path().parent_path() / "csrc" / "nemochonk" / "nemochonk_engine.cu";
    const std::filesystem::path srv = here.parent_path().parent_path() / "csrc" / "nemochonk" / "nemochonk_http_server.cpp";
    auto slurp = [](const std::filesystem::path& p) -> std::string {
        std::ifstream f(p);
        if (!f) return {};
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    const std::string e = slurp(eng);
    const std::string s = slurp(srv);
    assert(!e.empty() && !s.empty());

    // Env read default false:
    assert(e.find("resolve_bool_env(\"NEFON_B4_VRAM_IDX_SPLIT_TAIL\", false)") != std::string::npos);
    // Decode path fails closed (allow_split_tail=false):
    assert(e.find("step_v4_active, bd_topk_cap, /*allow_split_tail=*/false)") != std::string::npos);
    // Verify path belt-and-suspenders rollback if b4_pkt_partitions_ <= 0:
    assert(e.find("if (b4_vram_idx_step_active_ && b4_vram_idx_split_tail_step_active_ && b4_pkt_partitions_ <= 0)") != std::string::npos);
    // run_mixer refuses non-pkt fallback when split_tail_step_active_:
    assert(e.find("(!b4_vram_idx_split_tail_step_active_ ||") != std::string::npos);
    // run_mixer ALWAYS binds dual-pointer split-tail pkt indexer whenever split_tail_enabled_ (graph-key stability!):
    assert(e.find("use_split_tail_pkt ? w129a_scan_scope.saved_idx_cache : nullptr") != std::string::npos);
    assert(e.find("use_split_tail_pkt ? w129a_scan_scope.saved_d_pkt->slot_phys_base : nullptr") != std::string::npos);
    // HTTP /api/stats -> batch_unlock telemetry fields:
    assert(s.find("\"b4_vram_idx_split_tail_enabled\"") != std::string::npos);
    assert(s.find("\"b4_vram_idx_split_tail_steps\"") != std::string::npos);
    assert(s.find("\"b4_vram_idx_split_tail_host_bytes\"") != std::string::npos);

    std::puts("[T7] Static engine & HTTP telemetry wiring audit verified");
}

int main() {
    test_settings_registry_unique_and_default_off();
    test_flag_off_identical_to_7330681_and_live_4pi_split_tail();
    test_bounds_safety_and_straddling_watermark();
    test_partition_split_cpu_equivalence();
    test_graph_key_stability_and_signature_opaque_zero();
    test_static_engine_wiring_audit();
    std::puts("PASS Wave-130-D CPU tests (NEFON_B4_VRAM_IDX_SPLIT_TAIL hybrid GDDR6+Host split-tail index scan)");
    return 0;
}
