#include "nemochonk_w124_b4_prefill_turbo.hpp"
#include "nemochonk_lora_zero_qkv_hotswap.hpp"
#include "nemochonk_slot_prefix.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <string>

using namespace hf::nemochonk::w124;

static void boundaries() {
    assert(slice_budget(nullptr) == 2048 && slice_budget("2303") == 2048);
    assert(slice_budget("256") == 256 && slice_budget("512junk") == 2048);
    assert(slice_budget("999999999999999") == 2048);
    assert(skip_v4(true, false) && !skip_v4(true, true) && !skip_v4(false, false));
    assert(prefix_limit(8192, true, true, true, 256) == 8192);
    assert(prefix_limit(8192, true, false, false, 256) == 0);
    assert(prefix_limit(8192, true, false, true, 0) == 0);
    assert(prefix_limit(128, true, false, true, 256) == 0);
    const int prefix = prefix_limit(8192, true, false, true, 256);
    Tier hot{true, false, 8192, 8192, 3, 3, 24576};
    auto r = Reject::ok;
    assert(wide_rows(r, hot, 0, 8192, prefix, 4096, 512) == 4096);
    assert(wide_rows(r, hot, 4096, 8192, prefix, 4096, 512) == 3840);
    assert(wide_rows(r, hot, 0, 2048, prefix, 4096, 512) == 2048);
    assert(wide_rows(r, hot, prefix, 8192, prefix, 4096, 512) == 0 && r == Reject::tail);
    r = Reject::mtp;
    assert(wide_rows(r, hot, 0, 2048, prefix, 4096, 512) == 0 && r == Reject::mtp);
    r = Reject::ok;
    assert(wide_rows(r, hot, 0, 2048, prefix, 512, 512) == 0 && r == Reject::scratch);
    r = Reject::ok;
    assert(wide_rows(r, hot, 0, 511, prefix, 4096, 512) == 0 && r == Reject::short_range);
    assert(!hot.permits(8192, 1));
    hot.gdp_slot = 2;
    assert(!hot.permits(0, 4096));
    Tier spill{false, true, 65536, 8192, 1, 1, 65536};
    assert(spill.permits(4096, 4096) && spill.permits(8192, 4096));
    r = Reject::ok;
    assert(wide_rows(r, spill, 7936, 16384, 16384, 4096, 512) == 0 && r == Reject::straddle);
    spill.offset = 8192;
    assert(!spill.permits(8192, 4096));
    spill.offset = 65536;
    spill.hot = true;
    assert(!spill.permits(0, 4096));
}

static void schedule() {
    std::array<Prefill, 4> slots{};
    slots[1].total = 6400;
    slots[1].cursor = slots[1].restored = 256;
    slots[2].total = 4352;
    slots[3].total = 4097;
    std::array<int, 4> rows{0, 256, 0, 0};
    std::array<int, 4> saves{};
    bool abort = false;
    auto tick = [&](int slot, bool cancel_after = false) {
        Prefill& p = slots[slot];
        auto result = advance(p, true, 2048, [&] { return abort; },
            [&](int start, int end) {
                assert(start == rows[slot] && end > start && end - start <= 2048);
                rows[slot] = end;
                if (cancel_after) abort = true;
                if (end == p.total && p.aligned() < end)
                    p.aligned_state = std::make_shared<std::vector<uint8_t>>(1, 42);
            }, [&] {
                assert(rows[slot] == p.total && !abort);
                if (slot == 3) assert(p.aligned() == 4096 && p.aligned_state->at(0) == 42);
                ++saves[slot];
            });
        if (result == Result::Yield) ++rows[0]; // existing sibling's decode turn
        return result;
    };
    assert(tick(1) == Result::Yield && tick(2) == Result::Yield);
    assert(tick(1) == Result::Yield && saves[1] == 0);
    assert(tick(2, true) == Result::Cancelled && saves[2] == 0);
    assert(tick(2) == Result::Cancelled && rows[2] == 4096);
    abort = false;
    assert(tick(1) == Result::Complete && saves[1] == 1 && rows[0] == 3);
    assert(tick(3) == Result::Yield && tick(3) == Result::Yield && saves[3] == 0);
    assert(tick(3) == Result::Complete && saves[3] == 1);
    Prefill p;
    p.total = 8192;
    assert(p.next_end(false, 2048) == 8192 && p.next_end(true, 0) == 8192);
    assert(p.cache_tag() == 0);
    p.turbo = true;
    auto tag = p.cache_tag();
    p.skip = true;
    assert(tag && p.cache_tag() != tag);
    p.cursor = p.restored = p.total;
    assert(advance(p, true, 2048, [] { return false; }, [](int, int) { assert(false); },
                   [] { assert(false); }) == Result::Complete);
}

static void superbatch_unlock() {
    using hf::nemochonk::zero_qkv::should_suppress_answer_lora_in_prefill;
    const bool suppressed = should_suppress_answer_lora_in_prefill(true, true, true);
    assert(!prefill_lora(false, true, suppressed));
    assert(prefill_lora(true, true, suppressed));
    assert(prefill_lora(false, true, should_suppress_answer_lora_in_prefill(true, true, false)));
    assert(prefill_lora(false, true, should_suppress_answer_lora_in_prefill(false, true, true)));
    std::vector<int64_t> ids(53903, 7);
    Tier hot{true, false, 32768, 32768, 3, 3, 98304};
    Tier spill{false, true, 2097152, 32768, 3, 3, 6291456};
    for (int n : {23307, 53575, 53903}) {
        for (bool skip : {false, true}) {
            const int limit = prefix_limit(n, true, skip, true, 256);
            assert(limit == (skip ? n : n - 256));
            for (int budget : {2048, 4096}) {
                auto reason = Reject::ok;
                const int start = n > 32768 ? 32768 : 0;
                assert(wide_rows(reason, start ? spill : hot, start, start + budget, limit,
                                 4096, 512, ids.data() + start, false, 11, 12) == budget);
            }
        }
    }
    ids[2300] = 11;
    auto r = Reject::ok;
    assert(wide_rows(r, spill, 0, 4096, 53903, 4096, 512, ids.data(), false, 11, 12) == 2048);
    assert(wide_rows(r, spill, 2048, 6144, 53903, 4096, 512, ids.data()+2048, false, 11, 12) == 0);
    Counters c;
    c.reject(r);
    assert(c.last == Reject::decensor_mode && c.rejects[size_t(Reject::decensor_mode)] == 1);
    r = Reject::lora;
    assert(wide_rows(r, spill, 0, 4096, 53903, 4096, 512) == 0);
    c.reject(r);
    assert(c.fallbacks == 2 && !std::strcmp(reasons[size_t(c.last.load())], "lora"));

    int saved = 0;
    for (bool warm : {false, true}) {
        Prefill p;
        p.total = 53903;
        p.turbo = true;
        assert(p.peek(ids.data(), 53760, true) == -1 && p.peek(ids.data(), 53760, false) == 7);
        assert(p.peek(ids.data(), 2048, true) == 7 && p.peek(ids.data(), p.total, true) == -1);
        p.cursor = p.restored = hf::nemochonk::slot_prefix::deepest(true, p.total, 0,
            [&](int b) { return (b + 1) * 256 == saved; });
        Counters simulated;
        int processed = 0;
        while (advance(p, true, 2048, [] { return false; }, [&](int start, int end) {
            processed += end - start;
            auto gate = prefill_lora(false, true, suppressed) ? Reject::lora : Reject::ok;
            const int limit = prefix_limit(p.total, true, false, gate == Reject::ok, 256);
            const int rows = wide_rows(gate, spill, start, end, limit, 4096, 512,
                                       ids.data() + start, start > 2300, 11, 12);
            if (rows) {
                assert(start + rows <= limit);
                ++simulated.chunks;
                simulated.tokens += rows;
            } else simulated.reject(gate);
            if (start < p.aligned() && end > p.aligned())
                p.aligned_state = std::make_shared<std::vector<uint8_t>>(1);
        }, [&] {
            assert(!warm && p.aligned_state);
            saved = p.aligned();
        }) == Result::Yield) {}
        assert(saved == 53760 && processed == (warm ? 143 : 53903));
        if (warm) assert(simulated.chunks == 0 && simulated.last == Reject::tail);
        else assert(simulated.chunks > 0 && simulated.tokens > 32768);
    }
    std::puts("W124-B1 wide rows, decensor transitions, LoRA gates and W122 tail PASS");
}

static void non_moe_superbatch_fuse_clobber_regression() {
    int r1_tok = 1, mixed_tok = 2, sc_tok = 3, alt_tok = 4;
    // Direct predicate truth table.
    assert(!non_moe_sb_can_fuse_next_read(false, true, &r1_tok, &mixed_tok, &sc_tok, &mixed_tok));
    assert(!non_moe_sb_can_fuse_next_read(true, true, nullptr, &mixed_tok, &sc_tok, &mixed_tok));
    assert(!non_moe_sb_can_fuse_next_read(true, true, &r1_tok, nullptr, &sc_tok, &mixed_tok));
    // M_wide <= S (is_first && is_last): safe even when next_out1 == d_mixed_.
    assert(non_moe_sb_can_fuse_next_read(true, true, &r1_tok, &mixed_tok, &sc_tok, &mixed_tok));
    // M_wide > S (is_first && !is_last): FORBIDDEN when next_out1 or next_out2 aliases d_mixed_.
    assert(!non_moe_sb_can_fuse_next_read(true, false, &r1_tok, &mixed_tok, &sc_tok, &mixed_tok));
    assert(!non_moe_sb_can_fuse_next_read(true, false, &r1_tok, &alt_tok, &mixed_tok, &mixed_tok));
    assert(non_moe_sb_can_fuse_next_read(true, false, &r1_tok, &alt_tok, &sc_tok, &mixed_tok));

    // Exact 40-block Core-v7.5-S hybrid topology:
    // "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    enum class Ffn { Dense, None, Moe };
    struct Block { bool is_gdp; Ffn ffn; };
    const std::string pat =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    std::vector<Block> blocks;
    for (size_t i = 0; i < pat.size();) {
        const bool is_gdp = (pat[i] == 'M');
        assert(pat[i] == 'M' || pat[i] == '*');
        ++i;
        Ffn ffn = Ffn::None;
        if (i < pat.size() && pat[i] == '-') { ffn = Ffn::Dense; ++i; }
        else if (i < pat.size() && pat[i] == 'E') { ffn = Ffn::Moe; ++i; }
        blocks.push_back(Block{is_gdp, ffn});
    }
    assert(blocks.size() == 40);
    int n_dsa = 0, n_none = 0, n_dense = 0, n_moe = 0;
    for (const auto& b : blocks) {
        if (!b.is_gdp) ++n_dsa;
        if (b.ffn == Ffn::None) ++n_none;
        if (b.ffn == Ffn::Dense) ++n_dense;
        if (b.ffn == Ffn::Moe) ++n_moe;
    }
    assert(n_dsa == 8 && n_none == 8 && n_dense == 4 && n_moe == 28);

    struct Tag { int block = -1; int row_off = -1; bool operator==(const Tag&) const = default; };
    struct SimResult { int total_corrupt = 0; int dsa_corrupt = 0; int fused_count = 0; };

    // Simulates forward_prefill_superbatch + run_block_superbatch d_mixed_/d_sc_in_ lifetimes.
    auto simulate = [&](int M_wide, int S, bool pf_sb_graph_call, bool use_fix) -> SimResult {
        SimResult res{};
        Tag mixed_buf{}, sc_in_buf{};
        bool sb_first_read_done = false;
        const int n_blocks = int(blocks.size());
        for (int b = 0; b < n_blocks; ++b) {
            // Solo GDP segment graph resets sb_first_read_done at segment entry and suppresses
            // next_r1 at segment end (before every DSA block); batch slot_range_active_ disables it.
            const bool seg_start = pf_sb_graph_call && blocks[b].is_gdp && (b == 0 || !blocks[b - 1].is_gdp);
            if (seg_start) sb_first_read_done = false;
            const bool next_in_same_seg_or_eager =
                (b + 1 < n_blocks) &&
                (!pf_sb_graph_call || (blocks[b].is_gdp ? blocks[b + 1].is_gdp : !blocks[b + 1].is_gdp));
            const void* next_r1 = next_in_same_seg_or_eager ? &r1_tok : nullptr;
            const void* next_out1 = next_r1 ? &mixed_tok : nullptr;
            const void* next_out2 = (next_r1 && blocks[b + 1].ffn == Ffn::Moe) ? &sc_tok : nullptr;
            bool did_fuse_next = false;

            if (blocks[b].ffn != Ffn::Moe) {
                for (int off = 0; off < M_wide; off += S) {
                    const int cm = std::min(S, M_wide - off);
                    const bool is_first = (off == 0);
                    const bool is_last = (off + cm >= M_wide);
                    if (!(sb_first_read_done && is_first)) {
                        mixed_buf = Tag{b, off};
                    }
                    // Verify run_mixer sees exact (b, off) in d_mixed_.
                    if (!(mixed_buf == Tag{b, off})) {
                        ++res.total_corrupt;
                        if (!blocks[b].is_gdp) ++res.dsa_corrupt;
                    }
                    const bool fuse_out = use_fix
                        ? non_moe_sb_can_fuse_next_read(is_first, is_last, next_r1, next_out1, next_out2, &mixed_tok)
                        : (is_first && next_r1 != nullptr && next_out1 != nullptr);
                    if (fuse_out) {
                        mixed_buf = Tag{b + 1, 0};
                        if (next_out2) sc_in_buf = Tag{b + 1, 0};
                        did_fuse_next = true;
                        ++res.fused_count;
                    }
                }
            } else {
                // MoE block: Step 1 reads chunk 0..g-1 (reusing mixed_buf & sc_in_buf on off==0
                // when sb_first_read_done), Step 4 writes next_out1/next_out2 on hoist_off==0
                // and subsequent hoist chunks never touch d_mixed_/d_sc_in_.
                for (int off = 0; off < M_wide; off += S) {
                    const bool is_first = (off == 0);
                    Tag m_in = (sb_first_read_done && is_first) ? mixed_buf : Tag{b, off};
                    Tag s_in = (sb_first_read_done && is_first) ? sc_in_buf : Tag{b, off};
                    if (!(m_in == Tag{b, off}) || !(s_in == Tag{b, off})) {
                        ++res.total_corrupt;
                        if (!blocks[b].is_gdp) ++res.dsa_corrupt;
                    }
                }
                if (next_r1 && next_out1) {
                    mixed_buf = Tag{b + 1, 0};
                    if (next_out2) sc_in_buf = Tag{b + 1, 0};
                    did_fuse_next = true;
                    ++res.fused_count;
                }
            }
            sb_first_read_done = did_fuse_next;
        }
        return res;
    };

    // Pre-fix reproduction: M_wide==2048 (==S) is clean; M_wide==4096 (>S) in batch mode
    // corrupts ALL 8 DSA layers + 3 GDP blocks (11 total), while solo graph spares DSA (3 GDP).
    const auto bug_2048 = simulate(2048, 2048, /*pf_sb_graph_call=*/false, /*use_fix=*/false);
    assert(bug_2048.total_corrupt == 0 && bug_2048.dsa_corrupt == 0);
    const auto bug_4096_solo = simulate(4096, 2048, /*pf_sb_graph_call=*/true, /*use_fix=*/false);
    assert(bug_4096_solo.total_corrupt == 3 && bug_4096_solo.dsa_corrupt == 0);
    const auto bug_4096_batch = simulate(4096, 2048, /*pf_sb_graph_call=*/false, /*use_fix=*/false);
    assert(bug_4096_batch.total_corrupt == 11 && bug_4096_batch.dsa_corrupt == 8);

    // Fixed path: 0 corruptions across ALL widths and BOTH solo & batch modes, while preserving
    // full fusion at M_wide <= S and across all MoE blocks at M_wide > S.
    for (int m_wide : {1024, 2048, 4096, 8192}) {
        for (bool solo_graph : {false, true}) {
            const auto ok = simulate(m_wide, 2048, solo_graph, /*use_fix=*/true);
            assert(ok.total_corrupt == 0 && ok.dsa_corrupt == 0);
            if (!solo_graph && m_wide <= 2048) assert(ok.fused_count == 39);
            if (!solo_graph && m_wide > 2048) assert(ok.fused_count == 28);
        }
    }
    std::puts("W124-C1 non-MoE superbatch fuse_out clobber regression PASS (8/8 DSA + 32/32 GDP clean)");
}

static void multiturn_growing_prefix_cache_regression() {
    // Reproduces live Modell P0: growing multi-turn lengths 192262 -> 194954 -> 197239 -> 198647
    // must share the EXACT SAME cache_tag() while keeping aligned() <= total - v4_tail, AND
    // interleaved 2048-tok slicing must capture aligned_state even in penultimate slices or
    // when a slice ends right on aligned == count (< total).
    Prefill t1{}, t2{}, t3{}, t_skip{}, t_off{};
    t1.total = 192262; t1.turbo = true; t1.v4_tail = 256;
    t2.total = 194954; t2.turbo = true; t2.v4_tail = 256;
    t3.total = 197239; t3.turbo = true; t3.v4_tail = 256;
    t_skip.total = 192262; t_skip.turbo = true; t_skip.skip = true; t_skip.v4_tail = 256;
    t_off.total = 192262; t_off.turbo = false; t_off.v4_tail = 256;

    assert(t1.cache_tag() != 0);
    assert(t1.cache_tag() == t2.cache_tag() && t2.cache_tag() == t3.cache_tag());
    assert(t1.cache_tag() != t_skip.cache_tag());
    assert(t_off.cache_tag() == 0);

    // aligned() stays strictly <= total - v4_tail when turbo && !skip, and full boundary when skip.
    assert(t1.aligned() == 192000 && t1.aligned() <= t1.total - 256);
    assert(t2.aligned() == 194560 && t2.aligned() <= t2.total - 256);
    assert(t3.aligned() == 196864 && t3.aligned() <= t3.total - 256);
    assert(t_skip.aligned() == 192256); // 192262 - (192262 % 256) = 192256 (no V4 tail under skip=true)
    Prefill t_edge{};
    t_edge.total = 192050; t_edge.turbo = true; t_edge.v4_tail = 256;
    assert(t_edge.aligned() == 191744 && t_edge.aligned() <= t_edge.total - 256);

    // Simulate 3 growing turns with interleaved 2048-tok slicing and a persistent block store.
    std::vector<int> saved_blocks;
    uint64_t saved_tag = 0;
    const std::array<int, 4> lens = {192262, 194954, 197239, 194820}; // includes penultimate-slice & exact-boundary aligned!
    std::array<int, 4> restored_each{};
    for (size_t i = 0; i < lens.size(); ++i) {
        Prefill p{};
        p.total = lens[i];
        p.turbo = true;
        p.v4_tail = 256;
        if (saved_tag == p.cache_tag()) {
            p.restored = p.cursor = hf::nemochonk::slot_prefix::deepest(true, p.aligned(), 0,
                [&](int b) {
                    const int pos = (b + 1) * 256;
                    return std::find(saved_blocks.begin(), saved_blocks.end(), pos) != saved_blocks.end();
                });
        }
        restored_each[i] = p.restored;
        int saves = 0;
        while (advance(p, true, 2048, [] { return false; }, [&](int start, int end) {
            const int al = p.aligned();
            const bool stage = al > p.restored && al < p.total && al >= start && al <= end && !p.aligned_state;
            if (stage) p.aligned_state = std::make_shared<std::vector<uint8_t>>(1, 7);
        }, [&] {
            assert(p.aligned_state || p.cursor == p.aligned());
            saved_tag = p.cache_tag();
            saved_blocks.push_back(p.aligned());
            ++saves;
        }) == Result::Yield) {}
        if (i < 3) assert(saves == 1);
    }
    assert(restored_each[0] == 0);
    assert(restored_each[1] == 192000); // Turn 2 hits Turn 1 (98.48%!)
    assert(restored_each[2] == 194560); // Turn 3 hits Turn 2 (98.64%!)
    assert(restored_each[3] == 194560); // Exact 2048-aligned checkpoint restored cleanly!
    std::puts("W124-D multi-turn growing-length B=4 prefix cache & interleaved slice capture PASS");
}

int main() {
    multiturn_growing_prefix_cache_regression();
    non_moe_superbatch_fuse_clobber_regression();
    superbatch_unlock();
    boundaries();
    schedule();
    Counters c;
    c.verify(0, 1);
    c.verify(2, 1);
    c.verify(1, 2);
    c.verify(3, -1);
    assert(c.steps == 3 && c.verified == 6 && c.accepted == 2);
    std::puts("W124-A1 planner, resume, cancellation, checkpoint and batch verification PASS");
}
