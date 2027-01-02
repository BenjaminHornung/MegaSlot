// Wave-133-E: Spilled Graph VRAM Collapse CPU regression tests (0% GPU).
#include "nemochonk_w133_e_graph_vram_collapse.hpp"
#include "settings_registry.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <set>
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

struct MockW123 { bool tier_spilled = false; };
struct MockKey { MockW123 w123; };
struct MockEntry {
    void* exec = nullptr;
    MockKey key{};
    uint64_t last_use = 0;
};

MockEntry make_entry(uintptr_t exec, bool spilled, uint64_t last_use) {
    MockEntry e;
    e.exec = reinterpret_cast<void*>(exec);
    e.key.w123.tier_spilled = spilled;
    e.last_use = last_use;
    return e;
}

int count_live_spilled(const std::vector<std::vector<MockEntry>>& cache, int max_bucket) {
    int live = 0;
    const int hi = std::min<int>(max_bucket, static_cast<int>(cache.size()) - 1);
    for (int b = 1; b <= hi; ++b) {
        for (const auto& e : cache[b]) {
            if (e.exec && e.key.w123.tier_spilled) ++live;
        }
    }
    return live;
}

void test_slot_mask_collapse_helper() {
    check(hf::nemochonk::w133e::clamp_b4_graph_global_cap(0) == 0, "global cap 0 disabled");
    check(hf::nemochonk::w133e::clamp_b4_graph_global_cap(-5) == 0, "global cap negative disabled");
    check(hf::nemochonk::w133e::clamp_b4_graph_global_cap(1) == 16, "global cap clamps low to 16");
    check(hf::nemochonk::w133e::clamp_b4_graph_global_cap(16) == 16, "global cap 16 kept");
    check(hf::nemochonk::w133e::clamp_b4_graph_global_cap(48) == 48, "global cap 48 kept");
    check(hf::nemochonk::w133e::clamp_b4_graph_global_cap(256) == 256, "global cap 256 kept");
    check(hf::nemochonk::w133e::clamp_b4_graph_global_cap(999) == 256, "global cap clamps high to 256");

    const uint32_t mask = 0x15u;
    check(hf::nemochonk::w133e::collapse_spilled_verify_slot_mask(false, 0xabc, mask) == mask,
          "flag OFF preserves mask");
    check(hf::nemochonk::w133e::collapse_spilled_verify_slot_mask(true, 0u, mask) == mask,
          "collapsed==0 preserves mask");
    check(hf::nemochonk::w133e::collapse_spilled_verify_slot_mask(true, 0xabc, mask) == 0u,
          "flag ON + collapsed!=0 collapses mask");
    check(!hf::nemochonk::w133e::should_count_slot_mask_collapse(false, 0xabc, mask),
          "no count when OFF");
    check(!hf::nemochonk::w133e::should_count_slot_mask_collapse(true, 0u, mask),
          "no count when not collapsed");
    check(!hf::nemochonk::w133e::should_count_slot_mask_collapse(true, 0xabc, 0u),
          "no count when legacy already zero");
    check(hf::nemochonk::w133e::should_count_slot_mask_collapse(true, 0xabc, mask),
          "count when collapsed and legacy nonzero");
}

void test_slot_mask_b3_b2_reduction() {
    // B=3 active slots out of 4 physical slots => 4 choose 3 = 4 distinct active-slot masks.
    // (matches b4_active_slot_mask(gdp_slots,M) bit semantics: bit s set iff slot s active)
    const std::array<uint32_t, 4> b3_masks = {{
        (1u << 0) | (1u << 1) | (1u << 2),
        (1u << 0) | (1u << 1) | (1u << 3),
        (1u << 0) | (1u << 2) | (1u << 3),
        (1u << 1) | (1u << 2) | (1u << 3),
    }};
    std::set<uint32_t> masks_b3(b3_masks.begin(), b3_masks.end());
    check(masks_b3.size() == 4, "B=3 produces 4 distinct active_slot_masks (4x fanout)");

    // B=2 active slots out of 4 physical slots => 4 choose 2 = 6 distinct active-slot masks.
    const std::array<uint32_t, 6> b2_masks = {{
        (1u << 0) | (1u << 1),
        (1u << 0) | (1u << 2),
        (1u << 0) | (1u << 3),
        (1u << 1) | (1u << 2),
        (1u << 1) | (1u << 3),
        (1u << 2) | (1u << 3),
    }};
    std::set<uint32_t> masks_b2(b2_masks.begin(), b2_masks.end());
    check(masks_b2.size() == 6, "B=2 produces 6 distinct active_slot_masks (6x fanout)");

    // W133-E collapse: when perm_collapsed!=0 and flag ON, every case collapses to 0.
    for (uint32_t m : b3_masks) {
        check(hf::nemochonk::w133e::collapse_spilled_verify_slot_mask(true, 0xDEADu, m) == 0u,
              "B=3 collapsed mask is 0");
    }
    for (uint32_t m : b2_masks) {
        check(hf::nemochonk::w133e::collapse_spilled_verify_slot_mask(true, 0xBEEFu, m) == 0u,
              "B=2 collapsed mask is 0");
    }

    // OFF preserves legacy (no collapse).
    for (uint32_t m : b3_masks) {
        check(hf::nemochonk::w133e::collapse_spilled_verify_slot_mask(false, 0xDEADu, m) == m,
              "B=3 OFF preserves mask");
    }
}

void test_global_lru_eviction() {
    // Buckets 0..4, with B=0 unused (matches batch_verify_graph_cache_[MAX_BATCH_SLOTS+1]).
    std::vector<std::vector<MockEntry>> cache(5);
    cache[1] = {make_entry(0x101, true, 10), make_entry(0x102, false, 1)}; // one spilled, one hot
    cache[2] = {make_entry(0x201, true, 5),  make_entry(0x202, true, 20)};
    cache[3] = {make_entry(0x301, true, 7)};
    cache[4] = {make_entry(0x401, true, 30), make_entry(0x402, true, 2)};  // 0x402 is global LRU
    // Live spilled = 6 (all except 0x102).
    check(count_live_spilled(cache, 4) == 6, "initial live spilled count is 6");

    std::vector<uintptr_t> destroyed;
    auto destroy = [&](void* p) { destroyed.push_back(reinterpret_cast<uintptr_t>(p)); };

    // Cap 16, live 6 => no eviction.
    int ev = hf::nemochonk::w133e::evict_global_lru_spilled_verify_graphs_to_fit(cache, 4, 6, 16, destroy);
    check(ev == 0, "no eviction when under cap");
    check(destroyed.empty(), "no destroy when under cap");
    check(count_live_spilled(cache, 4) == 6, "live unchanged under cap");

    // Cap 6, live 6 => evict one (make room for one new capture).
    ev = hf::nemochonk::w133e::evict_global_lru_spilled_verify_graphs_to_fit(cache, 4, 6, 6, destroy);
    check(ev == 1, "evict one when live == cap");
    check(destroyed.size() == 1 && destroyed[0] == 0x402, "evicted global LRU spilled (0x402, last_use=2)");
    check(count_live_spilled(cache, 4) == 5, "live decremented after one eviction");

    // The evicted slot is cleared (exec nullptr).
    check(cache[4][1].exec == nullptr, "evicted slot cleared");
    check(cache[4][1].key.w123.tier_spilled == false, "evicted slot key cleared");

    // Cap 3, live 5 => evict until live < cap (defensive): 5>=3,4>=3,3>=3 => 3 evictions.
    destroyed.clear();
    ev = hf::nemochonk::w133e::evict_global_lru_spilled_verify_graphs_to_fit(cache, 4, 5, 3, destroy);
    check(ev == 3, "evict until live < cap (defensive)");
    check(destroyed.size() == 3, "three destroys");
    check(destroyed[0] == 0x201, "eviction 1 is 0x201 (last_use=5)");
    check(destroyed[1] == 0x301, "eviction 2 is 0x301 (last_use=7)");
    check(destroyed[2] == 0x101, "eviction 3 is 0x101 (last_use=10)");
    check(count_live_spilled(cache, 4) == 2, "live is 2 after evictions");
    check(count_live_spilled(cache, 4) < 3, "live < global_cap after eviction");

    // Hot (non-spilled) entry was never evicted.
    check(cache[1][1].exec == reinterpret_cast<void*>(0x102), "hot entry preserved");
    check(cache[1][1].key.w123.tier_spilled == false, "hot entry still non-spilled");
}

void test_global_cap_disabled() {
    std::vector<std::vector<MockEntry>> cache(5);
    cache[1] = {make_entry(0x101, true, 1)};
    std::vector<uintptr_t> destroyed;
    auto destroy = [&](void* p) { destroyed.push_back(reinterpret_cast<uintptr_t>(p)); };
    // cap 0 = disabled
    const int ev = hf::nemochonk::w133e::evict_global_lru_spilled_verify_graphs_to_fit(cache, 4, 1, 0, destroy);
    check(ev == 0, "cap 0 disables eviction");
    check(cache[1][0].exec == reinterpret_cast<void*>(0x101), "entry preserved when cap disabled");
}

void test_unify_bans_helper() {
    // Safe case: sampled, no fused argmax, no user bias, no nowait, no existing pkt row bans, buffers ok.
    check(hf::nemochonk::w133e::can_unify_shared_bans_for_graph_key(
              true, true, false, false, false, false, true, false, true),
          "safe sampled case is unifiable");
    // Flag OFF.
    check(!hf::nemochonk::w133e::can_unify_shared_bans_for_graph_key(
              false, true, false, false, false, false, true, false, true),
          "flag OFF fail-closed");
    // Fused argmax bakes ban host scalars.
    check(!hf::nemochonk::w133e::can_unify_shared_bans_for_graph_key(
              true, true, true, false, false, false, true, false, true),
          "fused argmax fail-closed");
    // Unsampled argmax bakes ban host scalars.
    check(!hf::nemochonk::w133e::can_unify_shared_bans_for_graph_key(
              true, false, false, false, false, false, true, false, true),
          "unsampled fail-closed");
    // User bias path.
    check(!hf::nemochonk::w133e::can_unify_shared_bans_for_graph_key(
              true, true, false, true, false, false, true, false, true),
          "has_user_bias fail-closed");
    // Nowait in graph bakes ban host scalars in static bias kernels.
    check(!hf::nemochonk::w133e::can_unify_shared_bans_for_graph_key(
              true, true, false, false, true, false, true, false, true),
          "nowait_in_graph fail-closed");
    // Already pkt row bans.
    check(!hf::nemochonk::w133e::can_unify_shared_bans_for_graph_key(
              true, true, false, false, false, true, true, false, true),
          "already pkt_row_bans no-op");
    // Missing row param buffers.
    check(!hf::nemochonk::w133e::can_unify_shared_bans_for_graph_key(
              true, true, false, false, false, false, false, false, true),
          "missing buffers fail-closed");
    // LP requested but no ban-saved buffer.
    check(!hf::nemochonk::w133e::can_unify_shared_bans_for_graph_key(
              true, true, false, false, false, false, true, true, false),
          "lp without saved buffer fail-closed");
    // LP requested and saved buffer present is ok.
    check(hf::nemochonk::w133e::can_unify_shared_bans_for_graph_key(
              true, true, false, false, false, false, true, true, true),
          "lp with saved buffer ok");
}

void test_settings_registry_unique() {
    std::set<std::string_view> names;
    int collapse_entries = 0;
    int cap_entries = 0;
    int bans_entries = 0;
    for (const auto& s : hf::settings::registry()) {
        const std::string_view nm(s.name);
        check(names.insert(nm).second, "settings_registry names are unique");
        if (nm == "NEFON_B4_GRAPH_COLLAPSE_SLOT_MASK") {
            ++collapse_entries;
            check(s.type == hf::settings::Type::Bool, "COLLAPSE_SLOT_MASK is bool");
            check(std::string_view(s.default_value) == "0", "COLLAPSE_SLOT_MASK defaults to 0");
        }
        if (nm == "NEFON_B4_GRAPH_GLOBAL_CAP") {
            ++cap_entries;
            check(s.type == hf::settings::Type::Int, "GRAPH_GLOBAL_CAP is int");
            check(std::string_view(s.default_value) == "0", "GRAPH_GLOBAL_CAP defaults to 0");
        }
        if (nm == "NEFON_B4_PKT_BANS_UNIFIED") {
            ++bans_entries;
            check(s.type == hf::settings::Type::Bool, "PKT_BANS_UNIFIED is bool");
            check(std::string_view(s.default_value) == "0", "PKT_BANS_UNIFIED defaults to 0");
        }
    }
    check(collapse_entries == 1, "NEFON_B4_GRAPH_COLLAPSE_SLOT_MASK registered exactly once");
    check(cap_entries == 1, "NEFON_B4_GRAPH_GLOBAL_CAP registered exactly once");
    check(bans_entries == 1, "NEFON_B4_PKT_BANS_UNIFIED registered exactly once");
}

} // namespace

int main() {
    test_slot_mask_collapse_helper();
    test_slot_mask_b3_b2_reduction();
    test_global_lru_eviction();
    test_global_cap_disabled();
    test_unify_bans_helper();
    test_settings_registry_unique();
    std::printf("test_w133_e_graph_vram_collapse_cpu: %d checks, %d fails\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
