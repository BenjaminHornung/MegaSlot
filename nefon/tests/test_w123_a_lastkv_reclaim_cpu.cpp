// CPU-only. Wave-123 Track A: compact LastKV hot tier (NEFON_LASTKV_RECLAIM=1).
// The simulator stores one tag per physical row and repeats the index arithmetic of the ring kernels in
// nemochonk_lastkv_device.cu; layout, ledger and run planner are the engine's own functions.
#include "nemochonk_kv_scratch_mirror.hpp"
#include "nemochonk_lastkv_reclaim.hpp"
#include "settings_registry.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace lk = hf::nemochonk::lastkv;
namespace v2 = lk::v2c;
using lk::Mode;

static constexpr uint64_t kKvAlloc = uint64_t(lk::kHotBudgetTokens) * 8 * lk::kKvRowBytes;
static constexpr uint64_t kIdxAlloc = uint64_t(lk::kHotBudgetTokens) * 8 * lk::kIdxRowBytes;

static lk::ReclaimFacts facts(Mode mode, int slots) {
    lk::ReclaimFacts f;
    f.requested = f.routing_active = f.hot_tier_active = f.stream_index = true;
    f.mode = mode;
    f.batch_slots = slots;
    f.disjoint_batch = slots > 1;
    f.hot_tokens = int(lk::kHotBudgetTokens);
    f.kv_row_bytes = lk::kKvRowBytes;
    f.idx_row_bytes = lk::kIdxRowBytes;
    f.kv_alloc_bytes = kKvAlloc;
    f.idx_alloc_bytes = kIdxAlloc;
    f.max_block = 4096;
    return f;
}

// ---- 1. byte layout -------------------------------------------------------
static void layouts() {
    const struct { Mode mode; int slots; uint32_t cap; } cases[] = {
        {Mode::two, 1, 506530}, {Mode::two, 4, 115112}, {Mode::one, 1, 1007141}, {Mode::one, 4, 224905}};
    for (const auto& c : cases) {
        const auto p = lk::plan_reclaim(facts(c.mode, c.slots));
        assert(p.ok && std::string(p.reason) == "compact");
        const auto& l = p.layout;
        assert(l.active && l.slot_hot_cap == c.cap && l.hot_tokens_cap == c.cap * uint32_t(c.slots));
        // Budget, and one more row per slot would not fit.
        const auto ref = v2::compact_layout(lk::contract_mode(c.mode), c.cap, uint32_t(c.slots));
        assert(l.budget_bytes == ref.total_bytes && l.budget_bytes <= lk::kHotBudgetBytes);
        assert(lk::build_hot_layout(c.mode, uint32_t(c.slots), c.cap + 1).budget_bytes > lk::kHotBudgetBytes);
        assert(l.kv_bytes <= kKvAlloc && l.idx_bytes <= kIdxAlloc);
        if (c.slots == 1) assert(l.budget_bytes == (c.mode == Mode::two ? 343932704ull : 343932776ull));
        // Every (layer, slot) block is disjoint from every other one, in both planes.
        for (const bool idx : {false, true}) {
            const uint64_t row = idx ? lk::kIdxRowBytes : lk::kKvRowBytes;
            std::vector<std::pair<uint64_t, uint64_t>> blocks;
            for (int q = 0; q < 8; ++q) {
                const bool ring = lk::donor(c.mode, q) != q;
                assert(l.hot_kv_is_ring[q] == ring && l.hot_kv_slot_cap[q] == (ring ? 5120u : c.cap));
                assert(l.hot_kv_layer_cap[q] == l.hot_kv_slot_cap[q] * uint32_t(c.slots));
                assert(l.hot_idx_layer_cap[q] == l.hot_kv_layer_cap[q]);
                const uint64_t off = idx ? l.idx_off(q, 1) : l.kv_off(q, 1);
                for (int s = 0; s < c.slots; ++s) {
                    const uint64_t a = off + l.phys_row(q, uint32_t(s), 0) * row;
                    blocks.push_back({a, a + l.hot_kv_slot_cap[q] * row});
                }
            }
            std::sort(blocks.begin(), blocks.end());
            for (size_t i = 1; i < blocks.size(); ++i) assert(blocks[i - 1].second <= blocks[i].first);
            assert(blocks.back().second == (idx ? l.idx_bytes : l.kv_bytes));
        }
        // A hot KV tier aliasing the pageable pool keeps that pool's layer stride.
        auto f = facts(c.mode, c.slots);
        f.kv_alias_stride = (1ull << 20) * lk::kKvRowBytes;
        f.kv_alloc_bytes = 8 * f.kv_alias_stride;
        const auto alias = lk::plan_reclaim(f);
        assert(alias.ok && alias.layout.budget_bytes == l.budget_bytes);
        for (int q = 0; q < 8; ++q) assert(alias.layout.kv_off(q, 7) == uint64_t(q) * f.kv_alias_stride);
        f.kv_alias_stride = uint64_t(l.hot_tokens_cap - 1) * lk::kKvRowBytes;
        assert(!lk::plan_reclaim(f).ok);
        std::printf("layout mode=%s B=%d slot_cap=%u budget=%llu kv=%llu idx=%llu PASS\n",
                    c.mode == Mode::two ? "8to2l" : "8to1l", c.slots, c.cap, (unsigned long long)l.budget_bytes,
                    (unsigned long long)l.kv_bytes, (unsigned long long)l.idx_bytes);
    }
}

// ---- 2. RECLAIM=0 keeps the uniform addressing ------------------------------
static void uniform_identity() {
    const lk::HotLayout off;
    assert(!off.active);
    for (const uint64_t stride : {131072ull * 256, 131072ull * 72, 524288ull * 256, 8388608ull * 72, 0ull})
        for (int q = 0; q < 8; ++q) {
            assert(off.kv_off(q, stride) == uint64_t(q) * stride);
            assert(off.idx_off(q, stride) == uint64_t(q) * stride);
        }
    auto f = facts(Mode::two, 1);
    f.requested = false;
    const auto p = lk::plan_reclaim(f);
    assert(!p.ok && !p.layout.active && std::string(p.reason) == "NEFON_LASTKV_RECLAIM=0");
    std::printf("RECLAIM=0 uniform identity PASS\n");
}

// ---- 3. tier simulator ------------------------------------------------------
struct Tier {
    lk::HotLayout l;
    lk::UndoLayout u;
    std::vector<uint64_t> phys, undo;  // KV plane and its undo rings, one tag per row
    std::vector<lk::LayerLedger> led;
    uint64_t version = 0;              // > 0: tags differ between two writes of the same row

    Tier(Mode mode, int slots, uint32_t undo_rows)
        : l(lk::plan_reclaim(facts(mode, slots)).layout),
          u(lk::undo_layout(mode, uint32_t(slots), undo_rows)),
          phys(l.kv_bytes / lk::kKvRowBytes, 0), undo(u.idx_offset / lk::kKvRowBytes, 0), led(size_t(slots) * 8) {
        assert(l.active);
    }
    // 12 bits version | 3 slot | 4 layer + 1 | 24 row
    uint64_t tag(int q, int s, uint32_t t) const {
        return version << 32 | uint64_t(s) << 28 | uint64_t(q + 1) << 24 | t;
    }
    size_t at(int q, int s, uint32_t t) const {
        return size_t(l.kv_off(q, 0) / lk::kKvRowBytes + l.phys_row(q, uint32_t(s), t));
    }
    size_t undo_at(int q, int s, uint32_t t) const {
        return size_t(u.kv_off(lk::consumer_ordinal(l.mode, q), uint32_t(s)) / lk::kKvRowBytes) + t % u.rows;
    }
    uint64_t load(int q, int s, uint32_t t, uint32_t end) const {
        const auto h = lk::row_home(t, end, u.rows);
        assert(h.row == (h.in_undo ? t % u.rows : t % lk::kRingRows));
        return h.in_undo ? undo.at(undo_at(q, s, t)) : phys.at(at(q, s, t));
    }
    // One consumer write: restore, then commit with the dropped rows moved to the undo ring.
    lk::WritePlan write(int q, int s, uint32_t past, uint32_t m) {
        auto& ledger = led.at(size_t(s) * 8 + size_t(q));
        const auto p = lk::plan_write(ledger, past, m, u.rows, l.slot_hot_cap);
        assert(p.error == lk::LedgerError::none);
        for (uint32_t r = p.restore_lo; r < p.restore_hi; ++r) phys.at(at(q, s, r)) = undo.at(undo_at(q, s, r));
        for (uint32_t r = past; r < past + m; ++r) {
            auto& row = phys.at(at(q, s, r));
            if (r >= lk::kRingRows) undo.at(undo_at(q, s, r - lk::kRingRows)) = row;
            row = tag(q, s, r);
        }
        ledger = p.next;
        return p;
    }
};

static std::vector<int> consumers(Mode mode) {
    std::vector<int> c;
    for (int q = 0; q < 8; ++q) if (lk::donor(mode, q) != q) c.push_back(q);
    return c;
}

// Every row 0..cap-1 on every layer and slot. A write may replace only the row that leaves its own
// window, so the ring holds [t-5119, t] after each step; full sweeps confirm it directly.
static void wraparound(Mode mode, int slots) {
    Tier z(mode, slots, 2048);
    const uint32_t cap = z.l.slot_hot_cap;
    uint64_t sweeps = 0;
    for (uint32_t t = 0; t < cap; ++t) {
        for (int s = 0; s < slots; ++s)
            for (int q = 0; q < 8; ++q) {
                const size_t a = z.at(q, s, t);
                const uint64_t before = z.phys.at(a);
                if (z.l.hot_kv_is_ring[q]) {
                    assert(before == (t >= 5120 ? z.tag(q, s, t - 5120) : 0));
                    const auto p = z.write(q, s, t, 1);
                    assert(p.first == (t > 5120 ? t - 5120 : 0) && p.restore_lo == p.restore_hi);
                } else {
                    assert(before == 0);
                    z.phys[a] = z.tag(q, s, t);
                }
            }
        if (t % 40009 == 0 || t == 5118 || t == 5119 || t == 5120 || t == 5121 || t == 10240 || t + 1 == cap) {
            ++sweeps;
            for (int s = 0; s < slots; ++s)
                for (int q : consumers(mode)) {
                    const auto& led = z.led[size_t(s) * 8 + size_t(q)];
                    for (uint32_t r = led.lo; r < led.end; ++r) assert(z.load(q, s, r, led.end) == z.tag(q, s, r));
                }
        }
    }
    // Cap end: linear donor rows are untouched and no row of another slot or layer leaked in.
    for (int s = 0; s < slots; ++s) {
        for (int q = 0; q < 8; ++q) {
            const uint32_t lo = z.l.hot_kv_is_ring[q] ? cap - 5120 : 0;
            for (uint32_t t = lo; t < cap; ++t) assert(z.phys[z.at(q, s, t)] == z.tag(q, s, t));
        }
        const int c = consumers(mode)[0];
        assert(lk::plan_write(z.led[size_t(s) * 8 + size_t(c)], cap, 1, 2048, cap).error == lk::LedgerError::over_cap);
    }
    std::printf("ring wraparound mode=%s slots=%d t=0..%u sweeps=%llu PASS\n", mode == Mode::two ? "8to2l" : "8to1l",
                slots, cap, (unsigned long long)sweeps);
}

// Prefill super-batches, decode, MTP verify with rejected drafts, V4 read-only re-reads and slot reuse
// against an oracle that keeps every row of every slot.
static void rollback_fuzz(uint32_t undo_rows, uint32_t wide, uint32_t chunk, uint32_t seed) {
    Tier z(Mode::two, 4, undo_rows);
    const auto cons = consumers(Mode::two);
    std::vector<std::vector<uint64_t>> oracle(4, std::vector<uint64_t>(z.l.slot_hot_cap, 0));  // layer 0 tags
    std::vector<uint32_t> cur(4, 0);
    std::mt19937 rng(seed);
    uint64_t rewinds = 0, restores = 0, refused = 0;
    const auto check = [&](int s, uint32_t first, uint32_t hi, uint32_t end) {
        for (int q : cons)
            for (uint32_t r = first; r < hi; ++r)
                assert(z.load(q, s, r, end) == oracle[size_t(s)][r] + (uint64_t(q) << 24));
    };
    for (int step = 0; step < 1500; ++step) {
        const int s = int(rng() % 4);
        uint32_t& pos = cur[size_t(s)];
        const uint32_t kind = rng() % 10;
        if (kind == 9 && rng() % 8 == 0) pos = 0;                         // new prompt in this slot
        else if (kind >= 7 && pos > 0) {                                  // deep rewind inside the undo ring
            const uint32_t d = 1 + rng() % std::min(undo_rows, pos);
            const auto& led = z.led[size_t(s) * 8];
            if (d <= pos && lk::window_lo(pos - d) >= led.lo) pos -= d;
            else {
                assert(pos == d || lk::plan_write(led, pos - d, 1, undo_rows, z.l.slot_hot_cap).error ==
                                       lk::LedgerError::rewind_lost);
                ++refused;
            }
        }
        const uint32_t total = kind < 3 ? 1 + rng() % wide : 1 + rng() % 16;
        if (pos + total > z.l.slot_hot_cap) { pos = 0; continue; }
        z.version = z.version % 4000 + 1;
        for (uint32_t off = 0; off < total; off += chunk) {               // micro-batches of one pass
            const uint32_t past = pos + off, m = std::min(chunk, total - off);
            const uint32_t old_end = z.led[size_t(s) * 8].end;
            rewinds += past > 0 && past < old_end;
            for (int q : cons) {
                const auto p = z.write(q, s, past, m);
                restores += p.restore_hi > p.restore_lo;
            }
            for (uint32_t r = past; r < past + m; ++r) oracle[size_t(s)][r] = z.tag(0, s, r);
            // The rows the new block attends to: [window_lo(past), past + m).
            check(s, lk::window_lo(past), past + m, past + m);
        }
        // V4 pass 2: re-read each micro-batch after the whole pass was stored.
        for (uint32_t off = 0; off < total; off += chunk) {
            const uint32_t past = pos + off, m = std::min(chunk, total - off);
            const auto& led = z.led[size_t(s) * 8];
            const auto p = lk::plan_read(led, past, m, undo_rows);
            assert(p.error == lk::LedgerError::none);
            check(s, p.first, past + m, led.end);
        }
        // Keep a random prefix of a small pass (rejected drafts).
        pos += total <= 16 ? 1 + rng() % total : total;
        assert(pos <= z.led[size_t(s) * 8].end);
    }
    assert(rewinds > 100 && restores > 100 && refused > 0);
    std::printf("rollback fuzz undo=%u wide=%u chunk=%u rewinds=%llu restores=%llu refused=%llu PASS\n", undo_rows,
                wide, chunk, (unsigned long long)rewinds, (unsigned long long)restores, (unsigned long long)refused);
}

// ---- 4. run planner against the certified causal split -----------------------
static void groups() {
    for (const auto& [past, m] : {std::pair<uint32_t, uint32_t>{0, 2048}, {4096, 2048}, {5119, 1}, {5120, 1}, {5119, 2},
                                  {5105, 16}, {115111, 1}, {110000, 2048}, {506529, 1}}) {
        uint32_t t = past;
        const uint32_t end = past + m, first = lk::window_lo(past);
        while (t < end) {
            const auto g = lk::next_group(t, end);
            assert(g.t0 == t && g.rows > 0 && g.rows <= (g.warm ? 16u : 5120u));
            for (uint32_t r = 0; r < g.rows; ++r) {
                const uint32_t row = t + r;
                const auto split = v2::decode_split(row);
                assert(v2::is_valid_causal_split(split));
                assert(g.warm == (split.far_count > 0));
                if (!g.warm) { assert(first == 0); continue; }
                // Engine: far0 = t0 + 1 - 5120, local stage base = far0 - first, both + r.
                const uint32_t far = t + 1 - lk::kRingRows + r, base = far - first;
                assert(far == split.far_count && first + base == row - 5119);
                assert(base + lk::kRingRows == row - first + 1 && base + lk::kRingRows <= lk::stage_layout(2048).rows);
                if (m <= 2048) assert(far <= past);  // donor rows stored before the pass
            }
            t += g.rows;
        }
        assert(t == end);
    }
    for (const uint32_t chunk : {512u, 2048u}) {
        const auto s = lk::stage_layout(chunk);
        assert(s.rows == 5120 + chunk && s.idx_offset >= s.rows * lk::kKvRowBytes);
        assert(s.ctl_offset >= s.idx_offset + s.rows * lk::kIdxRowBytes);
        assert(s.lse_offset >= s.ctl_offset + 4 * lk::kMaxM * 4 && s.total_bytes >= s.lse_offset + 3 * 16 * 16 * 4);
        assert((s.idx_offset | s.ctl_offset | s.lse_offset | s.total_bytes) % 256 == 0);
    }
    for (const Mode mode : {Mode::two, Mode::one}) {
        const auto u = lk::undo_layout(mode, 4, 4096);
        uint64_t next = 0;
        for (int q = 0; q < 8; ++q) {
            const int c = lk::consumer_ordinal(mode, q);
            assert((c < 0) == (lk::donor(mode, q) == q));
            if (c < 0) continue;
            for (uint32_t s = 0; s < 4; ++s, next += 4096) {
                assert(u.kv_off(c, s) == next * 256 && u.idx_off(c, s) == u.idx_offset + next * 72);
            }
        }
        assert(u.idx_offset == next * 256 && u.total_bytes == next * 328);
    }
    std::printf("run planner, stage and undo layouts PASS\n");
}

// ---- 5. fail-closed guards ----------------------------------------------------
static void guards() {
    const auto refused = [](auto edit, const char* part) {
        auto f = facts(Mode::two, 4);
        edit(f);
        const auto p = lk::plan_reclaim(f);
        assert(!p.ok && !p.layout.active && std::string(p.reason).find(part) != std::string::npos);
    };
    using F = lk::ReclaimFacts;
    refused([](F& f) { f.routing_active = false; }, "routing is not active");
    refused([](F& f) { f.hot_tokens = 65536; }, "131,072");
    refused([](F& f) { f.hot_tokens = 524288; }, "131,072");
    refused([](F& f) { f.hot_tier_active = false; }, "131,072");
    refused([](F& f) { f.kv_row_bytes = 512; }, "K4V2");
    refused([](F& f) { f.idx_row_bytes = 136; }, "INT4");
    refused([](F& f) { f.disjoint_batch = false; }, "disjoint");
    refused([](F& f) { f.batch_slots = 2; }, "no certified");
    refused([](F& f) { f.batch_slots = 3; }, "no certified");
    refused([](F& f) { f.mode = Mode::full_8l; }, "no certified");
    refused([](F& f) { f.stream_index = false; }, "STREAM_INDEX");
    refused([](F& f) { f.max_block = 8192; }, "super-batch");
    refused([](F& f) { f.max_block = 0; }, "super-batch");
    refused([](F& f) { f.conflict = "audit dumper"; }, "audit dumper");
    refused([](F& f) { f.idx_alloc_bytes = lk::plan_reclaim(facts(Mode::two, 4)).layout.idx_bytes - 1; }, "idx rows exceed");
    refused([](F& f) { f.kv_alloc_bytes = lk::plan_reclaim(facts(Mode::two, 4)).layout.kv_bytes - 1; }, "KV rows exceed");

    using E = lk::LedgerError;
    for (const uint32_t cap : {115112u, 224905u}) {
        const lk::LayerLedger full{cap - 5120 - 2048, cap};
        assert(lk::plan_write({cap - 8000, cap - 1}, cap - 1, 1, 2048, cap).error == E::none);
        assert(lk::plan_write(full, cap, 1, 2048, cap).error == E::over_cap);
        assert(lk::plan_write(full, cap - 1, 2, 2048, cap).error == E::over_cap);
        assert(lk::plan_write(full, cap + 1, 1, 2048, cap).error == E::over_cap);
        assert(lk::plan_write(full, 0xFFFFFFFFu, 2, 2048, cap).error == E::over_cap);
    }
    const lk::LayerLedger s{2952, 10120};  // ring [5000, 10120), undo [2952, 5000)
    assert(lk::plan_write(s, 10121, 1, 2048, 115112).error == E::gap);
    assert(lk::plan_write(s, 8072, 1, 2048, 115112).error == E::none);
    assert(lk::plan_write(s, 8071, 1, 2048, 115112).error == E::rewind_lost);
    assert(lk::plan_write(s, 10120, 2049, 2048, 115112).error == E::block_too_wide);
    assert(lk::plan_write(s, 10120, 0, 2048, 115112).error == E::block_too_wide);
    assert(lk::plan_write(s, 0, 2048, 2048, 115112).error == E::none);
    assert(lk::plan_read(s, 10120, 1, 2048).error == E::not_stored);
    assert(lk::plan_read(s, 8071, 1, 2048).error == E::not_stored);
    assert(lk::plan_read(s, 8072, 2048, 2048).error == E::none);
    for (const E e : {E::none, E::block_too_wide, E::over_cap, E::gap, E::rewind_lost, E::not_stored})
        assert(std::string(lk::ledger_error_name(e)) != "unknown");
    std::printf("fail-closed guards and caps 115112 / 224905 PASS\n");
}

// ---- 6. /health and flag defaults -----------------------------------------------
static void telemetry() {
    const auto listed = [](const nlohmann::json& j, const char* key, const char* path) {
        return std::any_of(j.at(key).begin(), j.at(key).end(), [&](const auto& e) { return e.at("path") == path; });
    };
    lk::Adapter a{};
    a.mode = Mode::two;
    a.contract_version = 2;
    lk::DeviceState s;
    for (const int state : {0, 1, 2, 3}) {  // off | routing | compact | compact flag without routing
        s.device_active = state != 0;
        s.routing_active = state == 1 || state == 2;
        s.reclaim_enabled = state >= 2;
        s.reclaim_reason = state == 2 ? "compact" : "NEFON_LASTKV_RECLAIM=0";
        s.slot_hot_cap = 115112;
        s.hot_tokens_cap = 460448;
        const auto j = lk::health(&a, s);
        const bool compact = state == 2;
        for (const char* path : {"capacity_reclaim", "prefill_k4v2"}) {
            assert(listed(j, "supported_paths", path) == compact);
            assert(listed(j, "gated_paths", path) == !compact);
        }
        assert(listed(j, "supported_paths", "solo_k4v2_decode") == s.routing_active);
        for (const char* path : {"pro7_remote", "pageable_8m"}) assert(listed(j, "gated_paths", path));
        assert(j.at("reclaim_reason") == s.reclaim_reason);
        assert(j.contains("reclaim_refusals") == compact);
        if (compact) assert(j.at("slot_hot_cap") == 115112 && j.at("hot_tokens_cap") == 460448);
    }
    for (const char* flag : {"NEFON_LASTKV_RECLAIM", "NEFON_LASTKV_ROUTING_ENABLE"}) {
        const auto* spec = hf::settings::find_spec(flag);
        assert(spec && std::string(spec->default_value) == "0");
    }
    using M = hf::nemochonk::KvScratchMirror;
    assert(std::string(M::step_blocker_name(M::StepBlocker::LastkvRouting)) == "lastkv_routing");
    std::printf("health, registry and mirror blocker PASS\n");
}

int main() {
    layouts();
    uniform_identity();
    groups();
    guards();
    telemetry();
    rollback_fuzz(2048, 2048, 2048, 1);
    rollback_fuzz(4096, 4096, 2048, 2);
    rollback_fuzz(4096, 4096, 512, 3);
    wraparound(Mode::two, 4);
    wraparound(Mode::two, 1);
    wraparound(Mode::one, 4);
    std::puts("test_w123_a_lastkv_reclaim_cpu: ALL PASS");
}
