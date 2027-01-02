// Wave-138-C: b4_spill_graph key churn histogram + safe pkt-collapse CPU regression tests (0% GPU).
#include "nemochonk_w138_c_graph_key_collapse.hpp"
#include "settings_registry.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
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

void test_unique_u64_set() {
    hf::nemochonk::w138c::UniqueU64Set s;
    check(s.count == 0, "unique set starts empty");
    check(!s.saturated, "unique set starts unsaturated");
    check(s.insert(42), "insert new value returns true");
    check(s.count == 1, "count becomes 1");
    check(!s.insert(42), "duplicate insert returns false");
    check(s.count == 1, "count stays 1 on duplicate");
    check(s.contains(42), "contains inserted value");
    check(!s.contains(7), "does not contain missing value");
    check(s.insert(7), "insert second value");
    check(s.insert(0), "insert zero");
    check(s.count == 3, "count 3");
    check(s.contains(0), "contains zero");
    s.reset();
    check(s.count == 0, "reset clears count");
    check(!s.contains(42), "reset clears values");

    // Saturation: fill to capacity.
    hf::nemochonk::w138c::UniqueU64Set full;
    for (int i = 0; i < hf::nemochonk::w138c::kW138CChurnUniqueCap; ++i) {
        check(full.insert(static_cast<uint64_t>(i + 1000)), "fill unique set");
    }
    check(full.count == static_cast<uint32_t>(hf::nemochonk::w138c::kW138CChurnUniqueCap),
          "unique set full count");
    // Next insert of a new value saturates / fails to insert.
    const bool inserted_over = full.insert(999999u);
    // Either it reports saturated and returns false, or it cannot insert.
    check(!inserted_over, "saturated set rejects new value");
    check(full.saturated, "saturated flag set");
    // Existing values still found.
    check(full.contains(1000), "saturated set still contains existing value");
    check(!full.contains(999999u), "saturated set does not claim unseen value");
}

void test_hash_helpers() {
    const uint64_t a = hf::nemochonk::w138c::w138c_hash_u64(0);
    const uint64_t b = hf::nemochonk::w138c::w138c_hash_u64(1);
    check(a != b, "hash_u64 distinguishes 0 and 1");

    hf::nemochonk::w138c::W138COtherKeyFields f1{};
    hf::nemochonk::w138c::W138COtherKeyFields f2{};
    f2.prefix_only = true;
    check(hf::nemochonk::w138c::hash_other_key_fields(f1) !=
          hf::nemochonk::w138c::hash_other_key_fields(f2),
          "other hash changes on prefix_only");
    f2 = f1; f2.sample_mode = 3;
    check(hf::nemochonk::w138c::hash_other_key_fields(f1) !=
          hf::nemochonk::w138c::hash_other_key_fields(f2),
          "other hash changes on sample_mode");
    hf::nemochonk::w138c::W138COtherKeyFields f3{};
    f3.phys_stride = 1024;
    check(hf::nemochonk::w138c::hash_other_key_fields(f1) !=
          hf::nemochonk::w138c::hash_other_key_fields(f3),
          "other hash changes on phys_stride");

    hf::nemochonk::w138c::W138CSampleKey s1[8]{};
    hf::nemochonk::w138c::W138CSampleKey s2[8]{};
    s2[0].temperature = 0.7f;
    check(hf::nemochonk::w138c::hash_sample_keys(s1, 8) !=
          hf::nemochonk::w138c::hash_sample_keys(s2, 8),
          "sample hash changes on temperature");
    s2[0] = {}; s2[3].top_k = 40;
    check(hf::nemochonk::w138c::hash_sample_keys(s1, 8) !=
          hf::nemochonk::w138c::hash_sample_keys(s2, 8),
          "sample hash changes on top_k");
}

hf::nemochonk::w138c::B4GraphKeyChurnSnapshot make_base_snap() {
    hf::nemochonk::w138c::B4GraphKeyChurnSnapshot s{};
    s.M = 4;
    s.slot_dk_packed = 0x01020304u;
    s.sample_hash = 111u;
    s.slot_perm_key = 0xABCDu;
    s.active_len_bucket = 18;
    s.active_slot_mask = 0xFu;
    s.b4_hard_mask = 0x3u;
    s.router_root_row_mask = 0x00010002u;
    s.lora_active = false;
    s.lora_variant = 0;
    s.adapter_hash = 0x99u;
    s.graph_gen = 7;
    s.vram_idx_pool = false;
    s.banned_tok = -1;
    s.banned_tok2 = -1;
    s.pkt_row_bans = false;
    s.other_hash = 555u;
    return s;
}

void test_churn_histogram_accuracy() {
    hf::nemochonk::w138c::B4GraphKeyChurnStats st;
    st.reset();
    check(st.total_miss_captures.load() == 0, "churn starts at zero");
    check(st.M.diff.load() == 0, "M diff starts at zero");
    check(st.M.unique.load() == 0, "M unique starts at zero");

    auto s0 = make_base_snap();
    st.record_miss_capture(s0);
    check(st.total_miss_captures.load() == 1, "total miss captures 1 after first");
    // First capture: no diffs (no previous), but uniques are recorded.
    check(st.M.diff.load() == 0, "no diff on first capture");
    check(st.M.unique.load() == 1, "M unique 1 after first");
    check(st.slot_dk_packed.unique.load() == 1, "slot_dk_packed unique 1");
    check(st.sample.unique.load() == 1, "sample unique 1");
    check(st.slot_perm_key.unique.load() == 1, "slot_perm_key unique 1");
    check(st.active_len_bucket.unique.load() == 1, "active_len_bucket unique 1");
    check(st.active_slot_mask.unique.load() == 1, "active_slot_mask unique 1");
    check(st.b4_hard_mask.unique.load() == 1, "b4_hard_mask unique 1");
    check(st.router_root_row_mask.unique.load() == 1, "router_root_row_mask unique 1");
    check(st.lora_active.unique.load() == 1, "lora_active unique 1");
    check(st.lora_variant.unique.load() == 1, "lora_variant unique 1");
    check(st.adapter_hash.unique.load() == 1, "adapter_hash unique 1");
    check(st.graph_gen.unique.load() == 1, "graph_gen unique 1");
    check(st.vram_idx_pool.unique.load() == 1, "vram_idx_pool unique 1");
    check(st.bans.unique.load() == 1, "bans unique 1");
    check(st.other.unique.load() == 1, "other unique 1");

    // Second capture identical: no diffs, no new uniques.
    st.record_miss_capture(s0);
    check(st.total_miss_captures.load() == 2, "total miss captures 2");
    check(st.M.diff.load() == 0, "identical capture no M diff");
    check(st.M.unique.load() == 1, "identical capture no new M unique");
    check(st.bans.diff.load() == 0, "identical capture no bans diff");

    // Third: change M only.
    auto s1 = s0;
    s1.M = 8;
    st.record_miss_capture(s1);
    check(st.total_miss_captures.load() == 3, "total miss captures 3");
    check(st.M.diff.load() == 1, "M diff increments");
    check(st.M.unique.load() == 2, "M unique becomes 2");
    check(st.slot_dk_packed.diff.load() == 0, "slot_dk_packed unchanged");
    check(st.sample.diff.load() == 0, "sample unchanged");
    check(st.other.diff.load() == 0, "other unchanged");

    // Fourth: change multiple fields.
    auto s2 = s1;
    s2.slot_dk_packed = 0xDEADu;
    s2.sample_hash = 222u;
    s2.slot_perm_key = 0xBEEFu;
    s2.active_len_bucket = 19;
    s2.active_slot_mask = 0xAu;
    s2.b4_hard_mask = 0x5u;
    s2.router_root_row_mask = 0x00020003u;
    s2.lora_active = true;
    s2.lora_variant = 2;
    s2.adapter_hash = 0x77u;
    s2.graph_gen = 8;
    s2.vram_idx_pool = true;
    s2.banned_tok = 992;
    s2.banned_tok2 = -1;
    s2.pkt_row_bans = true;
    s2.other_hash = 777u;
    st.record_miss_capture(s2);
    check(st.total_miss_captures.load() == 4, "total miss captures 4");
    check(st.M.diff.load() == 1, "M did not change this step");
    check(st.slot_dk_packed.diff.load() == 1, "slot_dk_packed diff");
    check(st.sample.diff.load() == 1, "sample diff");
    check(st.slot_perm_key.diff.load() == 1, "slot_perm_key diff");
    check(st.active_len_bucket.diff.load() == 1, "active_len_bucket diff");
    check(st.active_slot_mask.diff.load() == 1, "active_slot_mask diff");
    check(st.b4_hard_mask.diff.load() == 1, "b4_hard_mask diff");
    check(st.router_root_row_mask.diff.load() == 1, "router_root_row_mask diff");
    check(st.lora_active.diff.load() == 1, "lora_active diff");
    check(st.lora_variant.diff.load() == 1, "lora_variant diff");
    check(st.adapter_hash.diff.load() == 1, "adapter_hash diff");
    check(st.graph_gen.diff.load() == 1, "graph_gen diff");
    check(st.vram_idx_pool.diff.load() == 1, "vram_idx_pool diff");
    check(st.bans.diff.load() == 1, "bans diff");
    check(st.other.diff.load() == 1, "other diff");
    check(st.bans.unique.load() == 2, "bans unique 2");
    check(st.lora_active.unique.load() == 2, "lora_active unique 2");

    // Fifth: change only banned_tok2 (bans should diff).
    auto s3 = s2;
    s3.banned_tok2 = 993;
    st.record_miss_capture(s3);
    check(st.bans.diff.load() == 2, "bans diff increments on banned_tok2 change");
    check(st.other.diff.load() == 1, "other unchanged when only bans change");

    // Sixth: change only pkt_row_bans (bans should diff).
    auto s4 = s3;
    s4.pkt_row_bans = false;
    st.record_miss_capture(s4);
    check(st.bans.diff.load() == 3, "bans diff increments on pkt_row_bans change");
}

void test_churn_reset() {
    hf::nemochonk::w138c::B4GraphKeyChurnStats st;
    auto s = make_base_snap();
    st.record_miss_capture(s);
    s.M = 9;
    st.record_miss_capture(s);
    check(st.total_miss_captures.load() == 2, "pre-reset captures 2");
    check(st.M.diff.load() == 1, "pre-reset M diff 1");
    st.reset();
    check(st.total_miss_captures.load() == 0, "reset clears total");
    check(st.M.diff.load() == 0, "reset clears M diff");
    check(st.M.unique.load() == 0, "reset clears M unique");
    check(st.bans.diff.load() == 0, "reset clears bans diff");
    // After reset, first capture is baseline again (no diff).
    st.record_miss_capture(s);
    check(st.total_miss_captures.load() == 1, "post-reset first capture");
    check(st.M.diff.load() == 0, "post-reset no diff on first");
    check(st.M.unique.load() == 1, "post-reset unique 1");
}

void test_safe_collapse_invariants() {
    using namespace hf::nemochonk::w138c;

    // Flag OFF => bit-identical legacy key (no collapse).
    {
        W138CPktCollapseInput in{};
        in.flag_enabled = false;
        in.pkt_sampler_active = true;
        const auto r = resolve_pkt_collapse(in);
        check(!r.collapse_sample, "flag OFF: sample not collapsed");
        check(!r.collapse_b4_hard_mask, "flag OFF: b4_hard_mask not collapsed");
        check(!r.any(), "flag OFF: no collapse at all");
    }
    {
        W138CPktCollapseInput in{};
        in.flag_enabled = false;
        in.pkt_sampler_active = false;
        const auto r = resolve_pkt_collapse(in);
        check(!r.collapse_sample, "flag OFF + no pkt sampler: sample not collapsed");
        check(!r.collapse_b4_hard_mask, "flag OFF + no pkt sampler: b4_hard_mask not collapsed");
        check(!r.any(), "flag OFF + no pkt sampler: no collapse");
    }

    // Flag ON + pkt_sampler_active => sample collapsed, b4_hard_mask FAIL-CLOSED (never collapsed).
    // W138F-fix: b4_hard_mask is M_hard in packet-driven mode (baked host scalar/grid count in
    // compacted V4 graph capture) and a packed per-slot identity in baked mode; collapsing caused
    // live sq_intr GPU hang on 4x38K Spilled B=4 (graph hit replayed with mismatched M_hard).
    {
        W138CPktCollapseInput in{};
        in.flag_enabled = true;
        in.pkt_sampler_active = true;
        const auto r = resolve_pkt_collapse(in);
        check(r.collapse_sample, "flag ON + pkt_sampler_active: sample collapsed (device-packet driven)");
        check(!r.collapse_b4_hard_mask, "flag ON + pkt_sampler_active: b4_hard_mask NEVER collapsed (fail-closed)");
        check(r.any(), "flag ON + pkt_sampler_active: sample collapse only");
    }

    // Flag ON + !pkt_sampler_active => neither collapsed (sample fail-closed for mode 1 baked scalars;
    // b4_hard_mask fail-closed because M_hard is baked host scalar).
    {
        W138CPktCollapseInput in{};
        in.flag_enabled = true;
        in.pkt_sampler_active = false;
        const auto r = resolve_pkt_collapse(in);
        check(!r.collapse_sample, "flag ON + no pkt sampler: sample NOT collapsed (fail-closed)");
        check(!r.collapse_b4_hard_mask, "flag ON + no pkt sampler: b4_hard_mask NEVER collapsed (fail-closed)");
        check(!r.any(), "flag ON + no pkt sampler: no collapse (all fail-closed)");
    }

    // Determinism.
    for (int i = 0; i < 10; ++i) {
        W138CPktCollapseInput in{};
        in.flag_enabled = (i % 2) == 0;
        in.pkt_sampler_active = (i % 3) == 0;
        const auto a = resolve_pkt_collapse(in);
        const auto b = resolve_pkt_collapse(in);
        check(a.collapse_sample == b.collapse_sample, "collapse deterministic (sample)");
        check(a.collapse_b4_hard_mask == b.collapse_b4_hard_mask, "collapse deterministic (b4_hard_mask)");
    }

    // Fail-closed structural guard: the result type only exposes sample and b4_hard_mask.
    // active_len_bucket, router_root_row_mask, slot_dk_packed are NOT collapsible by API.
    // b4_hard_mask exists in the struct but must NEVER be collapsed (fail-closed).
    {
        W138CPktCollapseInput in{true, true};
        const auto r = resolve_pkt_collapse(in);
        const bool only_safe = (r.collapse_sample && !r.collapse_b4_hard_mask);
        check(only_safe, "only sample is collapsed (b4_hard_mask fail-closed)");
        // Compile-time / structural: no other fields in W138CPktCollapseResult.
        static_assert(sizeof(W138CPktCollapseResult) == sizeof(bool) * 2,
                      "collapse result has exactly 2 bools (sample, b4_hard_mask)");
    }
}

void test_collapse_application_semantics() {
    // Simulate the engine's apply logic: when collapse_sample is true, sample[] becomes zero.
    using namespace hf::nemochonk::w138c;

    // pkt_sampler_active path: sample[] is already zero by construction (engine.cu:40778),
    // but collapse is still safe/explicit.
    {
        W138CPktCollapseInput in{true, true};
        const auto r = resolve_pkt_collapse(in);
        check(r.collapse_sample, "pkt active => collapse_sample");
        // Simulate key.sample[] already zero.
        float temps[8] = {};
        float top_p[8] = {};
        float min_p[8] = {};
        int top_k[8] = {};
        // Apply: would zero them (no-op).
        for (int i = 0; i < 8; ++i) {
            if (r.collapse_sample) { temps[i] = 0; top_p[i] = 0; min_p[i] = 0; top_k[i] = 0; }
        }
        bool all_zero = true;
        for (int i = 0; i < 8; ++i) {
            all_zero = all_zero && temps[i] == 0.0f && top_p[i] == 0.0f && min_p[i] == 0.0f && top_k[i] == 0;
        }
        check(all_zero, "pkt active sample canonicalized to zero");
    }

    // Non-pkt path: sample[] must NOT be collapsed (would break mode 1 baked host scalars).
    {
        W138CPktCollapseInput in{true, false};
        const auto r = resolve_pkt_collapse(in);
        check(!r.collapse_sample, "non-pkt => sample NOT collapsed");
        float temps[8] = {0.7f, 0.8f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        // Apply: must not touch.
        for (int i = 0; i < 8; ++i) {
            if (r.collapse_sample) { temps[i] = 0; }
        }
        check(temps[0] == 0.7f && temps[1] == 0.8f, "non-pkt preserves sample values (fail-closed)");
    }

    // b4_hard_mask NEVER collapsed (fail-closed). This is the W138-C sq_intr regression:
    // collapsing b4_hard_mask to 0 let a graph captured for M_hard=2 replay on M_hard=3 (or vice versa),
    // causing stale row_map OOB reads in b4_rows_gather/scatter kernels => amdgpu sq_intr type 2 hang.
    {
        W138CPktCollapseInput in{true, false};
        const auto r = resolve_pkt_collapse(in);
        uint32_t mask = 0xA5u;
        if (r.collapse_b4_hard_mask) mask = 0u;
        check(mask == 0xA5u, "b4_hard_mask preserved when flag on (fail-closed)");
    }
    {
        W138CPktCollapseInput in{true, true};
        const auto r = resolve_pkt_collapse(in);
        uint32_t mask = 0x0003u; // packet-driven mode: mask == M_hard
        if (r.collapse_b4_hard_mask) mask = 0u;
        check(mask == 0x0003u, "b4_hard_mask preserved when flag on + pkt sampler (fail-closed)");
    }
    // b4_hard_mask not collapsed when flag off.
    {
        W138CPktCollapseInput in{false, true};
        const auto r = resolve_pkt_collapse(in);
        uint32_t mask = 0xA5u;
        if (r.collapse_b4_hard_mask) mask = 0u;
        check(mask == 0xA5u, "b4_hard_mask preserved when flag off");
    }
}

void test_b4_hard_mask_mhard_no_collision_regression() {
    // W138-C sq_intr regression (ac22eaa, 4x38K Spilled B=4, NEFON_B4_VERIFY_KEY_PKT_COLLAPSE=1):
    // collapsing b4_hard_mask to 0 made different M_hard values share one graph key.
    // The captured graph bakes M_hard as host scalar/grid count:
    //   - b4_pair_compaction_enter: st.M_hard=M_hard; v4_m2_stash_m_=M_hard (host state)
    //   - v4 micro loop: M = st.M_hard (baked kernel arg / grid dim)
    //   - b4_pair_compaction_gather/exit: n = st.M_hard (baked gather/scatter count)
    // launch_b4_compaction_build writes row_map[0..n_actual-1] from d_b4_hard_rows_ (device),
    // but gather/scatter kernels use baked n and do NOT bounds-check row_map[r] upper bound.
    // => replay with mismatched M_hard reads stale row_map => OOB => amdgpu sq_intr type 2.
    using namespace hf::nemochonk::w138c;

    // Simulate the engine key construction for two mixed-compaction steps with different M_hard.
    // Packet-driven mode: key.b4_hard_mask == rows_hard (M_hard).
    const uint32_t mask_mhard_2 = 2u; // 2 hard rows
    const uint32_t mask_mhard_3 = 3u; // 3 hard rows
    check(mask_mhard_2 != mask_mhard_3, "regression: different M_hard masks are distinct");

    // With flag ON (the old crashing config), collapse must NOT make them equal.
    W138CPktCollapseInput in{true, true};
    const auto r = resolve_pkt_collapse(in);
    check(!r.collapse_b4_hard_mask, "regression: b4_hard_mask collapse disabled (fail-closed)");

    uint32_t key_a = mask_mhard_2;
    uint32_t key_b = mask_mhard_3;
    if (r.collapse_b4_hard_mask) { key_a = 0u; key_b = 0u; } // must NOT happen
    check(key_a != key_b, "regression: M_hard=2 and M_hard=3 MUST NOT collide in graph key");
    check(key_a == 2u, "regression: M_hard=2 preserved");
    check(key_b == 3u, "regression: M_hard=3 preserved");

    // Legacy baked mode: packed per-slot nibbles (full identity) must also not collapse.
    // Example: slot0 hard with 2 rows => nibble 0x2; slot1 hard with 2 rows => nibble 0x20.
    const uint32_t packed_slot0_2rows = 0x00000002u;
    const uint32_t packed_slot1_2rows = 0x00000020u;
    check(packed_slot0_2rows != packed_slot1_2rows, "regression: different packed distributions are distinct");
    uint32_t ka = packed_slot0_2rows;
    uint32_t kb = packed_slot1_2rows;
    if (r.collapse_b4_hard_mask) { ka = 0u; kb = 0u; }
    check(ka != kb, "regression: different packed distributions MUST NOT collide");

    // Same M_hard, same mode is identity (no-op) -- canonical M_hard would be safe in packet-driven mode
    // but is unnecessary because mask already IS M_hard; fail-closed keeps it unchanged.
    uint32_t same_a = 2u;
    uint32_t same_b = 2u;
    if (r.collapse_b4_hard_mask) { same_a = 0u; same_b = 0u; }
    check(same_a == same_b, "regression: identical M_hard stays identical (no-op)");

    // Flag OFF also preserves.
    W138CPktCollapseInput off{false, true};
    const auto roff = resolve_pkt_collapse(off);
    uint32_t off_a = mask_mhard_2;
    uint32_t off_b = mask_mhard_3;
    if (roff.collapse_b4_hard_mask) { off_a = 0u; off_b = 0u; }
    check(off_a != off_b, "regression: flag OFF preserves distinct M_hard");
}

void test_settings_registry_uniqueness() {
    std::set<std::string_view> names;
    int pkt_collapse_count = 0;
    int duplicates = 0;
    for (const auto& s : hf::settings::registry()) {
        const std::string_view nm(s.name);
        if (!names.insert(nm).second) {
            ++duplicates;
            std::printf("FAIL: duplicate setting name: %s\n", s.name);
        }
        if (nm == "NEFON_B4_VERIFY_KEY_PKT_COLLAPSE") {
            ++pkt_collapse_count;
            check(s.type == hf::settings::Type::Bool, "pkt collapse type is bool");
            check(std::string_view(s.default_value) == "0", "pkt collapse default is 0");
        }
    }
    check(pkt_collapse_count == 1, "NEFON_B4_VERIFY_KEY_PKT_COLLAPSE appears exactly once");
    check(duplicates == 0, "settings registry has 0 duplicate names");
    check(!names.empty(), "settings registry not empty");
}

void test_bans_hash_distinguishes() {
    using hf::nemochonk::w138c::B4GraphKeyChurnStats;
    const auto h0 = B4GraphKeyChurnStats::bans_hash(-1, -1, false);
    const auto h1 = B4GraphKeyChurnStats::bans_hash(992, -1, false);
    const auto h2 = B4GraphKeyChurnStats::bans_hash(-1, 992, false);
    const auto h3 = B4GraphKeyChurnStats::bans_hash(-1, -1, true);
    const auto h4 = B4GraphKeyChurnStats::bans_hash(992, 993, true);
    check(h0 != h1, "bans hash distinguishes ban_a");
    check(h0 != h2, "bans hash distinguishes ban_b");
    check(h0 != h3, "bans hash distinguishes pkt_row_bans");
    check(h1 != h4, "bans hash distinguishes combined case");
}

} // namespace

int main() {
    test_unique_u64_set();
    test_hash_helpers();
    test_churn_histogram_accuracy();
    test_churn_reset();
    test_safe_collapse_invariants();
    test_collapse_application_semantics();
    test_b4_hard_mask_mhard_no_collision_regression();
    test_bans_hash_distinguishes();
    test_settings_registry_uniqueness();

    std::printf("w138c_graph_key_collapse_cpu: %d checks, %d FAILs\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
