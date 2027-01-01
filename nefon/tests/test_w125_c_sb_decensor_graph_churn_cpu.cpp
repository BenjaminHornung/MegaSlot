#include "nemochonk_w124_b4_prefill_turbo.hpp"
#include "nemochonk_w123_b4_spill_graphs.hpp"
#include "nemochonk_w123_b4_reuse_and_grid.hpp"
#include "settings_registry.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

using namespace hf::nemochonk;

static void test_per_row_decensor_schedule_4096() {
    constexpr int M = 4096;
    constexpr int64_t kThinkOpen = 34;
    constexpr int64_t kThinkClose = 35;
    constexpr float kBaseS = 1.0f;
    constexpr float kThinkS = 0.25f;

    // Multi-turn chat inside a single 4096-token superbatch with multiple [THINK]/[/THINK] pairs,
    // transitions at row 0, right before/after S=2048 micro-chunk boundary, repeated markers,
    // and transition on the final row 4095.
    std::vector<int64_t> tokens(M, 100);
    tokens[0] = kThinkOpen;
    tokens[300] = kThinkClose;
    tokens[1999] = kThinkOpen;
    tokens[2047] = kThinkClose;   // last row of micro-chunk 0
    tokens[2048] = kThinkOpen;    // first row of micro-chunk 1
    tokens[2049] = kThinkOpen;    // repeated open
    tokens[2560] = kThinkClose;
    tokens[3500] = kThinkOpen;
    tokens[4095] = kThinkClose;   // final row

    std::vector<float> sb_modes(M, -1.0f);
    const auto sched = w124::build_decensor_row_mode_schedule(
        tokens.data(), M, /*initial_think=*/false,
        kThinkOpen, kThinkClose, kBaseS, kThinkS, sb_modes.data());
    assert(!sched.final_think);
    assert(sched.mode_varies);

    // Reference: token-by-token forward_chunk(M=1) state machine.
    bool ref_think = false;
    std::vector<float> ref_modes(M, -1.0f);
    for (int m = 0; m < M; ++m) {
        if (tokens[m] == kThinkOpen) ref_think = true;
        else if (tokens[m] == kThinkClose) ref_think = false;
        ref_modes[m] = ref_think ? kThinkS : kBaseS;
    }
    assert(sched.final_think == ref_think);

    // Verify bit-for-bit equality across both S=2048 superbatch micro-chunks AND 512-row FP24 tiles.
    constexpr int S = 2048;
    constexpr int kTile = 512;
    int visited = 0;
    for (int off = 0; off < M; off += S) {
        const float* micro_ptr = sb_modes.data() + off;  // matches set_streams_row(off)
        const int cm = std::min(S, M - off);
        for (int t_off = 0; t_off < cm; t_off += kTile) {
            const float* tile_ptr = micro_ptr + t_off;   // matches run_dec_tile(t_row_off)
            const int tm = std::min(kTile, cm - t_off);
            for (int r = 0; r < tm; ++r) {
                const int global_row = off + t_off + r;
                assert(std::memcmp(&tile_ptr[r], &ref_modes[global_row], sizeof(float)) == 0);
                ++visited;
            }
        }
    }
    assert(visited == M);

    // Starting inside think mode with a closing transition and reopening at end.
    tokens.assign(M, 42);
    tokens[100] = kThinkClose;
    tokens[3900] = kThinkOpen;
    const auto sched2 = w124::build_decensor_row_mode_schedule(
        tokens.data(), M, /*initial_think=*/true,
        kThinkOpen, kThinkClose, kBaseS, kThinkS, sb_modes.data());
    assert(sched2.final_think);
    assert(sched2.mode_varies);
    assert(sb_modes[0] == kThinkS);
    assert(sb_modes[99] == kThinkS);
    assert(sb_modes[100] == kBaseS);
    assert(sb_modes[3899] == kBaseS);
    assert(sb_modes[3900] == kThinkS);
    assert(sb_modes[4095] == kThinkS);

    // Uniform case: no transitions -> mode_varies == false (zero H2D needed).
    tokens.assign(M, 42);
    const auto sched_uniform = w124::build_decensor_row_mode_schedule(
        tokens.data(), M, /*initial_think=*/true,
        kThinkOpen, kThinkClose, kBaseS, kThinkS, sb_modes.data());
    assert(sched_uniform.final_think);
    assert(!sched_uniform.mode_varies);
    for (int m = 0; m < M; ++m) assert(sb_modes[m] == kThinkS);

    // Equal strengths case (e.g. decensor strength == 0): transitions occur, but mode_varies == false.
    tokens[123] = kThinkClose;
    const auto sched_eq = w124::build_decensor_row_mode_schedule(
        tokens.data(), M, /*initial_think=*/true,
        kThinkOpen, kThinkClose, 0.0f, 0.0f, sb_modes.data());
    assert(!sched_eq.final_think);
    assert(!sched_eq.mode_varies);

    // Compare wide_rows with per_row_decensor OFF vs ON when a think token lands at offset 200.
    w124::Tier spill{false, true, 2097152, 32768, 1, 1, 2097152};
    tokens.assign(M, 42);
    tokens[200] = kThinkOpen;
    auto r_off = w124::Reject::ok;
    const int w_off = w124::wide_rows(r_off, spill, 65536, 65536 + M, 100000,
                                      4096, 2048, tokens.data(), false, kThinkOpen, kThinkClose,
                                      /*per_row_decensor=*/false);
    assert(w_off == 0 && r_off == w124::Reject::decensor_mode);

    auto r_on = w124::Reject::ok;
    const int w_on = w124::wide_rows(r_on, spill, 65536, 65536 + M, 100000,
                                     4096, 2048, tokens.data(), false, kThinkOpen, kThinkClose,
                                     /*per_row_decensor=*/true);
    assert(w_on == 4096 && r_on == w124::Reject::ok);
}

static void test_unaligned_prologue_and_w122_aligned_capture() {
    using namespace w124;
    const Tier spill{false, true, 2097152, 32768, 2, 2, 4194304};
    constexpr int kStart = 76100;  // 76100 % 256 == 68 (unaligned delta start)
    constexpr int kTotal = 82000;
    constexpr int kV4Tail = 256;
    constexpr int kStep = 256;     // v4_scratch_rows_ == 256
    constexpr int kWide = 4096;
    constexpr int kChunk = 2048;

    Prefill p{};
    p.total = kTotal;
    p.restored = 75000;
    p.v4_tail = kV4Tail;
    p.turbo = true;
    p.skip = false;
    const int aligned = p.aligned();  // (82000 - 256) rounded down to 256 = 81664
    assert(aligned == 81664);
    const int prefix_end = prefix_limit(kTotal, /*v4=*/true, /*skip=*/false, /*compatible=*/true, kV4Tail);
    assert(prefix_end == 81744);

    // Run full prefill_slot_range loop simulation for both flag OFF (legacy) and flag ON.
    auto simulate = [&](bool flag_on, int& out_sb_chunks, int& out_sb_tokens,
                        int& out_align_rejects, bool& out_captured_aligned,
                        bool& out_mirrored_prefix_end) {
        out_sb_chunks = 0;
        out_sb_tokens = 0;
        out_align_rejects = 0;
        out_captured_aligned = false;
        out_mirrored_prefix_end = false;
        const bool stage = (aligned > p.restored && aligned < kTotal && aligned >= kStart && aligned <= kTotal);
        for (int off = kStart; off < kTotal;) {
            if (stage && off == aligned) {
                assert(!out_captured_aligned);
                out_captured_aligned = true;
            }
            const int stop = stage && off < aligned ? aligned : kTotal;
            const bool prefix = off < prefix_end;
            auto reason = Reject::ok;
            const int wide = wide_rows(reason, spill, off, stop, prefix_end, kWide, kChunk,
                                       nullptr, false, -1, -1, flag_on);
            const int prologue = !wide
                ? unaligned_prologue_rows(flag_on, Reject::ok, spill, off, stop, prefix_end, kWide, kChunk, kStep)
                : 0;
            const int cm = wide ? wide
                : (prologue > 0 ? prologue
                                : std::min(kStep, (prefix ? std::min(stop, prefix_end) : stop) - off));
            assert(cm > 0);
            assert(off + cm <= stop);
            if (prefix) assert(off + cm <= prefix_end);
            if (wide) {
                assert(off % 256 == 0);
                ++out_sb_chunks;
                out_sb_tokens += wide;
            } else {
                if (prefix && reason == Reject::alignment) ++out_align_rejects;
            }
            off += cm;
            if (prefix && off == prefix_end) out_mirrored_prefix_end = true;
        }
        assert(out_captured_aligned);
        assert(out_mirrored_prefix_end);
    };

    int off_sb_chunks = 0, off_sb_tokens = 0, off_align_rej = 0;
    bool off_cap = false, off_mir = false;
    simulate(false, off_sb_chunks, off_sb_tokens, off_align_rej, off_cap, off_mir);
    // Legacy bug: fixed step=256 stays at %256==68 for every single chunk up to aligned!
    assert(off_sb_chunks == 0 && off_sb_tokens == 0);
    assert(off_align_rej >= 20);

    int on_sb_chunks = 0, on_sb_tokens = 0, on_align_rej = 0;
    bool on_cap = false, on_mir = false;
    simulate(true, on_sb_chunks, on_sb_tokens, on_align_rej, on_cap, on_mir);
    // Fix: 1 single 188-token prologue aligns 76100 -> 76288, then 4096 + 1280 = 5376 tokens in SuperBatch!
    assert(on_align_rej == 1);
    assert(on_sb_chunks == 2);
    assert(on_sb_tokens == 4096 + 1280);
    assert(on_cap && on_mir);

    // Edge cases for unaligned_prologue_rows:
    // 1. Already aligned -> 0
    assert(unaligned_prologue_rows(true, Reject::ok, spill, 76288, 81664, 81744, 4096, 2048, 256) == 0);
    // 2. Remaining < prologue + 512 -> 0 (not worth splitting when superbatch can't follow)
    assert(unaligned_prologue_rows(true, Reject::ok, spill, 76100, 76100 + 188 + 511, 81744, 4096, 2048, 256) == 0);
    // 3. Exact boundary rem == prologue + 512 -> returns 188
    assert(unaligned_prologue_rows(true, Reject::ok, spill, 76100, 76100 + 188 + 512, 81744, 4096, 2048, 256) == 188);
    // 4. Gate failure -> 0
    assert(unaligned_prologue_rows(true, Reject::lora, spill, 76100, 81664, 81744, 4096, 2048, 256) == 0);
    // 5. Hot tier boundary: aligning to hot_cap leaves 0 hot rows -> tier.permits(32768, 512) == false -> 0
    const Tier hot{true, false, 32768, 32768, 0, 0, 0};
    assert(unaligned_prologue_rows(true, Reject::ok, hot, 32700, 40000, 40000, 4096, 2048, 256) == 0);
    // 6. Hot tier with room for >=512 rows after prologue -> succeeds
    assert(unaligned_prologue_rows(true, Reject::ok, hot, 30000, 32768, 32768, 4096, 2048, 256) == (256 - 30000 % 256));
    // 7. Smaller step clamps safely
    assert(unaligned_prologue_rows(true, Reject::ok, spill, 76100, 81664, 81744, 4096, 2048, 64) == 64);
}

static void test_spill_graph_invalidation_matrix_and_churn() {
    using namespace w123;

    const B4SpillGraphInvariant base_inv{
        /*kv_ptr=*/0x7f0000000000ULL,
        /*idx_ptr=*/0x7f0100000000ULL,
        /*pkt_ptr=*/0x7f0200000000ULL,
        /*phys_stride=*/2097152,
        /*kv_layer_bytes=*/64ULL << 20,
        /*idx_layer_bytes=*/16ULL << 20,
    };
    assert(base_inv.valid());

    // 1. Flag OFF => NEVER preserve (100% legacy wipe behavior).
    assert(!b4_spill_graph_can_preserve_on_destroy(
        false, B4SpillGraphInvalidateReason::TierToggle, base_inv, base_inv));

    // 2. Flag ON + TierToggle + identical valid invariant => SAFE SKIP.
    assert(b4_spill_graph_can_preserve_on_destroy(
        true, B4SpillGraphInvalidateReason::TierToggle, base_inv, base_inv));

    // 3. Flag ON + ANY non-TierToggle reason => MANDATORY DESTROY (fail-closed).
    const B4SpillGraphInvalidateReason mandatory_reasons[] = {
        B4SpillGraphInvalidateReason::Mandatory,
        B4SpillGraphInvalidateReason::EngineInit,
        B4SpillGraphInvalidateReason::EngineRelease,
        B4SpillGraphInvalidateReason::VerifyGraphsToggle,
        B4SpillGraphInvalidateReason::MaskReservedChange,
        B4SpillGraphInvalidateReason::GdpDecayShiftChange,
    };
    for (auto r : mandatory_reasons) {
        assert(!b4_spill_graph_can_preserve_on_destroy(true, r, base_inv, base_inv));
    }

    // 4. Flag ON + TierToggle + ANY invariant change or empty snapshot => MANDATORY DESTROY.
    {
        B4SpillGraphInvariant empty{};
        assert(!empty.valid());
        assert(!b4_spill_graph_can_preserve_on_destroy(
            true, B4SpillGraphInvalidateReason::TierToggle, empty, base_inv));
        assert(!b4_spill_graph_can_preserve_on_destroy(
            true, B4SpillGraphInvalidateReason::TierToggle, base_inv, empty));

        auto mut = base_inv; mut.kv_ptr += 4096;
        assert(!b4_spill_graph_can_preserve_on_destroy(
            true, B4SpillGraphInvalidateReason::TierToggle, base_inv, mut));
        mut = base_inv; mut.idx_ptr += 4096;
        assert(!b4_spill_graph_can_preserve_on_destroy(
            true, B4SpillGraphInvalidateReason::TierToggle, base_inv, mut));
        mut = base_inv; mut.pkt_ptr += 256;
        assert(!b4_spill_graph_can_preserve_on_destroy(
            true, B4SpillGraphInvalidateReason::TierToggle, base_inv, mut));
        mut = base_inv; mut.phys_stride = 1048576;
        assert(!b4_spill_graph_can_preserve_on_destroy(
            true, B4SpillGraphInvalidateReason::TierToggle, base_inv, mut));
        mut = base_inv; mut.kv_layer_bytes += 4096;
        assert(!b4_spill_graph_can_preserve_on_destroy(
            true, B4SpillGraphInvalidateReason::TierToggle, base_inv, mut));
        mut = base_inv; mut.idx_layer_bytes += 4096;
        assert(!b4_spill_graph_can_preserve_on_destroy(
            true, B4SpillGraphInvalidateReason::TierToggle, base_inv, mut));
    }

    // 5. Bucket coarsening + scan-grid capture upper bound coupling across 76K..238K.
    // Every length in [65536, 262143] maps to bucket 18 with capture upper bound 262,144 >= row_len.
    for (int len : {65536, 76000, 100000, 131071, 131072, 183000, 238000, 262143}) {
        const int bkt_on = b4_active_len_bucket_for_tier(len, /*tier_spilled=*/true, /*churn_fix=*/true);
        assert(bkt_on == 18);
        const int upper = 1 << bkt_on;
        assert(upper == 262144 && upper >= len);
        B4ActiveLenGridInput grid{};
        grid.enabled = true;
        grid.scan_len = upper;
        grid.slot_cap = 2097152;
        grid.topk = 2048;
        grid.scores_buf_bytes = 64ULL << 20;
        grid.m_now = 1;
        grid.idx_is_vram = false;
        assert(b4_active_len_seq_cap(grid) >= len);
        assert(b4_active_len_partitions(grid) <= kStreamIndexMaxDecodeP);
    }
    // Flag OFF preserves exact power-of-2 boundary at 131,072.
    assert(b4_active_len_bucket_for_tier(76000, true, false) == 17);
    assert(b4_active_len_bucket_for_tier(131072, true, false) == 18);
    // Hot tier never merges bucket 17 -> 18 even when churn_fix=true.
    assert(b4_active_len_bucket_for_tier(76000, false, true) == 17);
    // Lengths >= 262,144 advance cleanly to bucket 19.
    assert(b4_active_len_bucket_for_tier(262144, true, true) == 19);

    // 6. Simulate 40 idle-drain rearm/spill cycles over 16 spilled verify shapes (80K & 180K):
    struct SimEntry {
        int exec = 0;
        int shape = 0;
        B4SpillGraphKeyExt w123{};
        uint64_t last_use = 0;
    };
    auto sim_bursts = [&](bool churn_fix) {
        std::array<SimEntry, 64> cache{};
        B4SpillGraphStats stats{};
        B4SpillGraphInvariant cap_inv{};
        uint32_t gen_hot = 0;
        uint32_t gen_spilled = 0;
        uint64_t clock = 0;
        int next_exec = 1;

        auto destroy_batch = [&](B4SpillGraphInvalidateReason reason, const B4SpillGraphInvariant& cur_inv) {
            const bool preserve = b4_spill_graph_can_preserve_on_destroy(churn_fix, reason, cap_inv, cur_inv);
            stats.record_destroy(preserve);
            for (auto& e : cache) {
                if (preserve && e.exec && e.w123.tier_spilled) continue;
                e = {};
            }
            if (!preserve) clock = 0;
            ++gen_hot;
            if (!preserve) {
                ++gen_spilled;
                cap_inv = {};
            }
        };

        auto lookup_or_capture = [&](int shape, bool spilled, int max_len) {
            B4SpillGraphKeyExt k{};
            k.tier_spilled = spilled;
            k.phys_stride = spilled ? base_inv.phys_stride : 32768;
            k.active_len_bucket = b4_active_len_bucket_for_tier(max_len, spilled, churn_fix);
            k.active_slot_mask = 0xFu;
            k.graph_gen = (churn_fix && spilled) ? gen_spilled : gen_hot;
            SimEntry* hit = nullptr;
            SimEntry* victim = &cache[0];
            for (auto& e : cache) {
                if (e.exec && e.shape == shape && e.w123 == k) { hit = &e; break; }
                if (victim->exec && (!e.exec || e.last_use < victim->last_use)) victim = &e;
            }
            if (hit) {
                hit->last_use = ++clock;
                if (spilled) stats.record_hit();
            } else {
                *victim = {next_exec++, shape, k, ++clock};
                if (spilled) {
                    cap_inv = base_inv;
                    stats.record_capture();
                }
            }
        };

        // 40 bursts: each burst runs 8 shapes at 80K + 8 shapes at 180K (spilled), then idle rearm + re-spill.
        for (int burst = 0; burst < 40; ++burst) {
            for (int s = 0; s < 8; ++s) lookup_or_capture(s, true, 80000);
            for (int s = 0; s < 8; ++s) lookup_or_capture(s, true, 180000);
            // Hot tier solo turn between bursts
            destroy_batch(B4SpillGraphInvalidateReason::TierToggle, base_inv);
            lookup_or_capture(0, false, 16000);
            // Next >32K Pi burst spills back to pageable
            destroy_batch(B4SpillGraphInvalidateReason::TierToggle, base_inv);
        }
        // Mandatory invalidation (GDP decay shift) MUST destroy all spilled entries even when churn_fix=true.
        destroy_batch(B4SpillGraphInvalidateReason::GdpDecayShiftChange, base_inv);
        int live_after_mandatory = 0;
        for (const auto& e : cache) live_after_mandatory += (e.exec != 0);
        assert(live_after_mandatory == 0);
        return std::tuple{stats.captures.load(), stats.hits.load(),
                          stats.destroy_calls.load(), stats.destroy_skipped.load()};
    };

    const auto [cap_off, hit_off, dcalls_off, dskip_off] = sim_bursts(false);
    const auto [cap_on, hit_on, dcalls_on, dskip_on] = sim_bursts(true);
    // Legacy: 40 bursts * 16 shapes (8 at bucket 17 + 8 at bucket 18) = 640 captures, 0 skips!
    assert(cap_off == 640 && hit_off == 0 && dcalls_off == 81 && dskip_off == 0);
    // Churn fix: 8 shapes captured ONCE (merged bucket 18), 632 hits, 80/81 destroys skipped!
    assert(cap_on == 8 && hit_on == 632 && dcalls_on == 81 && dskip_on == 80);
}

static void test_settings_registry_defaults_and_uniqueness() {
    const auto& defs = hf::settings::registry();
    std::set<std::string> seen;
    bool found_decensor = false;
    bool found_churn = false;
    for (const auto& d : defs) {
        const std::string name(d.name);
        assert(seen.insert(name).second && "duplicate env var in settings_registry.hpp");
        if (name == "NEFON_B4_SB_PER_ROW_DECENSOR") {
            assert(d.type == hf::settings::Type::Bool);
            assert(std::strcmp(d.default_value, "0") == 0);
            found_decensor = true;
        } else if (name == "NEFON_B4_SPILL_GRAPH_CHURN_FIX") {
            assert(d.type == hf::settings::Type::Bool);
            assert(std::strcmp(d.default_value, "0") == 0);
            found_churn = true;
        }
    }
    assert(found_decensor && found_churn);
}

int main() {
    test_per_row_decensor_schedule_4096();
    test_unaligned_prologue_and_w122_aligned_capture();
    test_spill_graph_invalidation_matrix_and_churn();
    test_settings_registry_defaults_and_uniqueness();
    std::printf("PASS: test_w125_c_sb_decensor_graph_churn_cpu\n");
    return 0;
}
