// Wave-146-C CPU-only verification suite (0% GPU, zero :4481/:4482 contact).
// Covers:
//   - N98-H70A: Global Cold-Expert Selector (tie-break, inv_perm remapping, fail-closed,
//               and real 13-Wave 7.516B-hit cold-hit reduction for cold_slots in {117, 1400}).
//   - N101-H96C: 2 MiB Hugepage RcuTrieSlab RAII mapping (alignment, mode, move/reinit,
//                zero-leak munmap, and 4R+1W concurrent RCU stress test).
//   - N96-H37B: 64-byte per-row mixed-adapter INT8_PER_RANK table layout, footprint math,
//               zero cross-slot contamination, gfx1100 CPOL=0b100 contract, stable-addr guard.
//   - settings_registry.hpp: all 3 new flags registered, default "0", Bool, 0 duplicates.

#include "nemochonk_w144_e_rcu_vcache_trie_and_dyn_nret.hpp"
#include "nemochonk_w146_c_global_cold_and_l2_lora.hpp"
#include "settings_registry.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace w144e = hf::nemochonk::w144e;
namespace w146c = hf::nemochonk::w146c;

static int g_checks = 0;

static void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::abort();
    }
}

// -----------------------------------------------------------------------------
// Pillar 1: N98-H70A Global Cold-Expert Selector
// -----------------------------------------------------------------------------
static void test_global_cold_synthetic_and_fail_closed() {
    // 2 layers x 4 experts; layer 0 is cold-heavy, layer 1 is hot-heavy.
    // orig hits:
    //   L0: [1, 1, 2, 100]
    //   L1: [50, 50, 50, 50]
    const std::vector<uint64_t> hits_orig = {1, 1, 2, 100, 50, 50, 50, 50};

    // Deterministic tie-break: (1, id=0), (1, id=1), (2, id=2) are selected as cold-3.
    const auto sel = w146c::select_global_cold_experts(hits_orig, 2, 4, 3);
    check(sel.ok, "synthetic global cold select ok");
    check(sel.cold_slots_selected == 3, "selected 3 cold slots");
    check(sel.resident_experts == 5, "5 resident experts");
    check(sel.global_cold_hits == 4ULL, "global cold hits == 1+1+2 == 4");
    check(sel.uniform_cold_hits == 52ULL, "uniform cold hits == (1+1) + 50 == 52");
    check(sel.cold_orig_list.size() == 3u, "cold list size 3");
    check(sel.cold_orig_list[0].first == 0 && sel.cold_orig_list[0].second == 0, "tie-break #0 = (0,0)");
    check(sel.cold_orig_list[1].first == 0 && sel.cold_orig_list[1].second == 1, "tie-break #1 = (0,1)");
    check(sel.cold_orig_list[2].first == 0 && sel.cold_orig_list[2].second == 2, "cold #2 = (0,2)");
    check(sel.per_layer_cold_count[0] == 3 && sel.per_layer_cold_count[1] == 0,
          "all 3 coldest live in layer 0");
    check(sel.upload_order_new.front().first == 0 && sel.upload_order_new.front().second == 3,
          "hottest expert (0,3)=100 uploaded first");
    check(sel.upload_order_new.back().first == 0 && sel.upload_order_new.back().second == 0,
          "coldest expert (0,0)=1 uploaded last");

    // HotPerm bijection + inv_perm round-trip
    // Layer 0 perm[new_e] = orig_e: [3, 2, 1, 0]
    // Layer 1 perm[new_e] = orig_e: [2, 0, 3, 1]
    const std::vector<std::vector<int32_t>> perm = {
        {3, 2, 1, 0},
        {2, 0, 3, 1},
    };
    std::vector<std::vector<int32_t>> inv_perm;
    std::string err;
    check(w146c::build_inv_perm_from_perm(perm, 2, 4, inv_perm, &err), "build_inv_perm ok");
    bool ok_new = false, ok_orig = false;
    const auto counts_new = w146c::remap_counts_original_to_new(hits_orig, 2, 4, inv_perm, &ok_new, &err);
    check(ok_new && counts_new[0] == 100ULL && counts_new[3] == 1ULL, "orig->new remap exact");
    const auto roundtrip = w146c::remap_counts_new_to_original(counts_new, 2, 4, inv_perm, &ok_orig, &err);
    check(ok_orig && roundtrip == hits_orig, "new->orig round-trip exact");

    const auto sel_hp = w146c::select_global_cold_from_new_counts(counts_new, 2, 4, 3, inv_perm);
    check(sel_hp.ok, "select_global_cold_from_new_counts ok");
    check(sel_hp.is_cold_orig == sel.is_cold_orig, "orig cold mask invariant under HotPerm");
    check(sel_hp.global_cold_hits == sel.global_cold_hits, "global cold hits invariant under HotPerm");
    // Under layer 0 perm=[3,2,1,0], orig 0,1,2 map to new 3,2,1.
    check(sel_hp.is_cold_new[0] == 0u && sel_hp.is_cold_new[1] == 1u &&
              sel_hp.is_cold_new[2] == 1u && sel_hp.is_cold_new[3] == 1u,
          "new_e cold mask correctly remapped via inv_perm");
    check(sel_hp.upload_order_new.front().first == 0 && sel_hp.upload_order_new.front().second == 0,
          "hottest expert in HotPerm space is (0, new_e=0)");

    // cold_slots=0 priority-order mode (resident_budget drives eviction)
    const auto sel_ord = w146c::select_global_cold_experts(hits_orig, 2, 4, 0, inv_perm);
    check(sel_ord.ok && sel_ord.cold_slots_selected == 0 && sel_ord.upload_order_new.size() == 8u,
          "cold_slots=0 builds full global upload priority order");

    // Fail-closed checks
    check(!w146c::select_global_cold_experts(hits_orig, 0, 4, 1).ok, "reject L=0");
    check(!w146c::select_global_cold_experts(hits_orig, 2, 0, 1).ok, "reject E=0");
    check(!w146c::select_global_cold_experts(hits_orig, 2, 4, -1).ok, "reject cold_slots<0");
    check(!w146c::select_global_cold_experts(hits_orig, 3, 4, 1).ok, "reject size mismatch");

    const std::vector<std::vector<int32_t>> dup_perm = {{0, 0, 1, 2}, {0, 1, 2, 3}};
    check(!w146c::build_inv_perm_from_perm(dup_perm, 2, 4, inv_perm, &err), "reject duplicate perm");
    const std::vector<std::vector<int32_t>> ragged_perm = {{0, 1, 2, 3}, {0, 1, 2}};
    check(!w146c::build_inv_perm_from_perm(ragged_perm, 2, 4, inv_perm, &err), "reject non-uniform perm");
}

static void test_global_cold_real_13waves() {
    const std::string path = "/home/hornung/AI/scratch/w145_rocket/live_expert_hits_13waves.json";
    std::ifstream probe(path);
    if (!probe) {
        std::printf("[w146c] SKIP real 13-wave JSON check (file not present: %s)\n", path.c_str());
        return;
    }
    probe.close();

    std::vector<uint64_t> hits;
    std::string err;
    check(w146c::load_expert_hits_counts_json_minimal(path, 28, 512, hits, &err),
          "load real 13-Wave live_expert_hits_13waves.json");
    check(hits.size() == 28u * 512u, "28 x 512 == 14,336 experts");

    for (int cold_slots : {117, 1400}) {
        const auto res = w146c::select_global_cold_experts(hits, 28, 512, cold_slots);
        check(res.ok, "13-Wave global cold selection ok");
        check(res.total_hits == 7515791065ULL, "exact 13-Wave total_hits == 7,515,791,065");
        check(res.cold_slots_selected == cold_slots, "exact cold_slots selected");
        check(res.global_cold_hits < res.uniform_cold_hits,
              "global cold selection strictly beats uniform per-layer");
        check(res.reduction_vs_uniform_pct > 70.0,
              "global cold reduction > 70% on real 13-Wave data");

        std::printf(
            "[w146c] N98-H70A 13-Wave cold_slots=%d: uniform=%llu (%.6f%%) -> global=%llu (%.6f%%) "
            "reduction=-%.2f%% (%.2fx)\n",
            cold_slots,
            static_cast<unsigned long long>(res.uniform_cold_hits),
            res.uniform_cold_hit_pct,
            static_cast<unsigned long long>(res.global_cold_hits),
            res.global_cold_hit_pct,
            res.reduction_vs_uniform_pct,
            res.speedup_factor);

        if (cold_slots == 117) {
            check(res.uniform_cold_hits == 406668ULL, "13-Wave uniform-117 == 406,668");
            check(res.global_cold_hits == 20918ULL, "13-Wave global-117 == 20,918");
            check(res.reduction_vs_uniform_pct > 94.0, "13-Wave global-117 reduction > 94%");
        } else if (cold_slots == 1400) {
            check(res.uniform_cold_hits == 32775734ULL, "13-Wave uniform-1400 (U50) == 32,775,734");
            check(res.global_cold_hits == 8403443ULL, "13-Wave global-1400 == 8,403,443");
            check(res.reduction_vs_uniform_pct > 74.0, "13-Wave global-1400 reduction > 74%");
        }
    }

    // Verify HotPerm invariance on real 13-Wave data using a deterministic reversible shuffle.
    std::vector<std::vector<int32_t>> inv_perm(28, std::vector<int32_t>(512, 0));
    for (int l = 0; l < 28; ++l) {
        for (int e = 0; e < 512; ++e) {
            inv_perm[static_cast<size_t>(l)][static_cast<size_t>(e)] = (e * 17 + l * 31) & 511;
        }
    }
    bool ok_new = false;
    const auto hits_new = w146c::remap_counts_original_to_new(hits, 28, 512, inv_perm, &ok_new, &err);
    check(ok_new, "13-Wave orig->new remap ok");
    const auto r_orig = w146c::select_global_cold_experts(hits, 28, 512, 1400);
    const auto r_hp = w146c::select_global_cold_from_new_counts(hits_new, 28, 512, 1400, inv_perm);
    check(r_hp.ok && r_hp.global_cold_hits == r_orig.global_cold_hits &&
              r_hp.is_cold_orig == r_orig.is_cold_orig,
          "13-Wave global-1400 HotPerm inv_perm invariance exact");
}

// -----------------------------------------------------------------------------
// Pillar 2: N101-H96C 2 MiB Hugepage RcuTrieSlab RAII
// -----------------------------------------------------------------------------
static void test_hugepage_raii_and_slab() {
    // Direct RAII mapping tests: allocate, align, write/read, move, re-init, destroy (0 leaks).
    w144e::RcuHugepageMapping m1;
    check(!m1.active(), "default mapping inactive");
    check(m1.allocate(64u * 1024u), "allocate 64 KiB rounded to 2 MiB succeeds");
    check(m1.active(), "mapping active");
    check(m1.is_2mib_aligned(), "mapping pointer is exact 2 MiB aligned");
    check(m1.map_len() == w144e::kHugePage2MiB, "map_len rounded to exact 2 MiB");
    check(m1.mode() == w144e::RcuBackingMode::HugeTLB ||
              m1.mode() == w144e::RcuBackingMode::ThpMadvise2M ||
              m1.mode() == w144e::RcuBackingMode::Normal4K,
          "active backing mode reported honestly");

    auto* b = static_cast<uint8_t*>(m1.data());
    b[0] = 0xABu;
    b[64u * 1024u - 1u] = 0xCDu;

    // Move constructor preserves pointer/mode & empties source.
    w144e::RcuHugepageMapping m2(std::move(m1));
    check(!m1.active() && m1.raw_ptr() == nullptr, "moved-from mapping cleared");
    check(m2.active() && m2.is_2mib_aligned(), "moved-to mapping active and aligned");
    check(static_cast<uint8_t*>(m2.data())[0] == 0xABu &&
              static_cast<uint8_t*>(m2.data())[64u * 1024u - 1u] == 0xCDu,
          "data preserved across move constructor");

    // Re-allocate triggers munmap of previous raw_ptr/raw_len cleanly.
    check(m2.allocate(3u * 1024u * 1024u), "re-allocate 3 MiB -> 4 MiB");
    check(m2.map_len() == 4u * 1024u * 1024u && m2.is_2mib_aligned(), "4 MiB rounded & aligned");

    // Move assign empties source and unmaps target's previous mapping.
    w144e::RcuHugepageMapping m3;
    check(m3.allocate(128u * 1024u), "allocate m3");
    const void* p2 = m2.data();
    m3 = std::move(m2);
    check(!m2.active() && m3.data() == p2 && m3.is_2mib_aligned(), "move-assign exact");

    std::printf("[w146c] N101-H96C RcuHugepageMapping mode=%s aligned_2m=%d map_len=%zu raw_len=%zu\n",
                w144e::rcu_backing_mode_name(m3.mode()),
                m3.is_2mib_aligned() ? 1 : 0,
                m3.map_len(),
                m3.raw_len());

    // Default slab (use_hugepage=false) stays VectorHeap (100% legacy).
    w144e::RcuTrieSlab vec_slab;
    check(vec_slab.init(65536u, false), "vector slab init ok");
    check(vec_slab.backing_mode() == w144e::RcuBackingMode::VectorHeap, "default stays VectorHeap");
    check(!vec_slab.is_2mib_aligned(), "vector slab does not claim 2 MiB hugepage alignment");

    // Hugepage slab (use_hugepage=true) + zero-alloc copy_from check.
    w144e::RcuTrieSlab hp_a, hp_b;
    check(hp_a.init(65536u, true), "hugepage slab A init ok");
    check(hp_b.init(65536u, true), "hugepage slab B init ok");
    check(hp_a.is_2mib_aligned() && hp_b.is_2mib_aligned(), "both slabs 2 MiB aligned");
    const void* b_addr_before = hp_b.find_bucket(0ULL);
    w144e::RcuTrieSlot s;
    s.key_hash = 0x123456789ULL;
    s.next_token = 777;
    s.file_id = 1u;
    s.gen_epoch = 1u;
    check(hp_a.insert_or_update(s, nullptr), "insert into hugepage slab A");
    hp_b.copy_from(hp_a);
    check(hp_b.find_bucket(0ULL) == b_addr_before, "copy_from reused 2 MiB mapping in-place (0 alloc)");
    const auto* bkt = hp_b.find_bucket(s.key_hash);
    check(bkt != nullptr && bkt[0].next_token == 777, "copy_from copied slot data");
    hp_b.clear();
    check(hp_b.live_count() == 0u && hp_b.find_bucket(s.key_hash)[0].gen_epoch == w144e::kEmptyEpoch,
          "clear zeroes hugepage slab");

    // Full RcuSharedRepoTrie with 2 MiB hugepage slabs under 4R+1W concurrent stress.
    w144e::RcuSharedRepoTrie trie;
    w144e::VcacheRcuBudgetRequest req;
    req.requested_cap_mib = 48.0;
    const auto dec = trie.init(req, 524288u, 51200u, /*use_hugepage=*/true);
    check(dec.ok && trie.initialized(), "hugepage RcuSharedRepoTrie init ok");
    check(trie.all_slabs_2mib_aligned(), "base + both delta slabs are 2 MiB aligned");

    constexpr size_t kKeys = 64;
    constexpr uint16_t kFid = 5u;
    std::vector<uint64_t> khs(kKeys);
    for (size_t i = 0; i < kKeys; ++i) {
        int32_t ctx[2] = {static_cast<int32_t>(i), 4242};
        khs[i] = w144e::hash_suffix_key(ctx, 2);
        check(trie.seed_base(khs[i], static_cast<int32_t>(i), kFid), "seed hugepage trie base");
    }

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> torn{0};
    std::vector<std::thread> readers;
    for (size_t rid = 0; rid < 4; ++rid) {
        readers.emplace_back([&, rid]() {
            size_t idx = rid * 7u;
            while (!stop.load(std::memory_order_relaxed)) {
                idx = (idx + 1u) % kKeys;
                const auto r = trie.lookup_with_reader(rid, khs[idx]);
                if (r.hit) {
                    const uint32_t v = static_cast<uint32_t>(r.next_token);
                    const bool ok_base = (v == static_cast<uint32_t>(idx));
                    const bool ok_delta = ((v & 0xFFFFu) == static_cast<uint32_t>(idx)) && ((v >> 16) >= 1u);
                    if (!ok_base && !ok_delta) torn.fetch_add(1ULL, std::memory_order_relaxed);
                }
            }
        });
    }
    std::vector<w144e::RcuSharedRepoTrie::DeltaEdit> batch(kKeys);
    for (uint32_t round = 1; round <= 100; ++round) {
        for (size_t i = 0; i < kKeys; ++i) {
            batch[i] = {khs[i], static_cast<int32_t>((round << 16) | static_cast<uint32_t>(i)), kFid};
        }
        (void)trie.apply_file_edit(kFid, batch.data(), batch.size());
    }
    stop.store(true, std::memory_order_release);
    for (auto& t : readers) t.join();
    check(torn.load() == 0ULL, "0 torn reads on 2 MiB hugepage RcuSharedRepoTrie (4R+1W)");
}

// -----------------------------------------------------------------------------
// Pillar 3: N96-H37B 64 B Mixed-Adapter INT8_PER_RANK & CPOL Contract
// -----------------------------------------------------------------------------
static void test_per_row_int8_lora_64b_and_cpol() {
    static_assert(sizeof(w146c::PerRowPtrTable8<int>) == 64);
    static_assert(alignof(w146c::PerRowPtrTable8<int>) == 64);
    static_assert(w146c::kInt8LoRABytesPerAdapter == 7869440u);
    static_assert(w146c::kGfx1100CpolL2Only == 4u);

    const double mib_per_ad = static_cast<double>(w146c::kInt8LoRABytesPerAdapter) / (1024.0 * 1024.0);
    const double k12_pair_mib = 24.0 * mib_per_ad;
    const double four_layers_mib = 4.0 * (static_cast<double>(w146c::kInt8LoRABytesPerAdapter) / 40.0) /
                                   (1024.0 * 1024.0);
    check(std::abs(mib_per_ad - 7.5048828125) < 1e-9, "7.5048828125 MiB/adapter");
    check(k12_pair_mib <= 184.0 && std::abs(k12_pair_mib - 180.1171875) < 1e-7,
          "24 adapters == 180.1171875 MiB <= 184 MiB");
    check(four_layers_mib < 0.76 && (6.0 - four_layers_mib) > 5.24,
          "4 active layers == 0.7505 MiB << 6 MiB L2");

    // Simulate 64-byte B=4 mixed-adapter table: rows 0,1,3 live, row 2 parked, rows 4..7 null.
    struct FakeDesc {
        int8_t a_val;
        int8_t b_val;
        float scale;
    };
    const FakeDesc ad_a{3, 2, 0.5f};
    const FakeDesc ad_b{-4, 5, 0.25f};
    const FakeDesc ad_c{7, -1, 1.0f};
    w146c::PerRowPtrTable8<FakeDesc> tbl;
    tbl.row_table[0] = &ad_a;
    tbl.row_table[1] = &ad_b;
    tbl.row_table[2] = nullptr;  // parked / base-only
    tbl.row_table[3] = &ad_c;
    check(tbl.active_slot_count() == 3u, "3 active slots, 1 parked, 4 null");
    check(tbl.is_slot_parked(2u) && tbl.is_slot_parked(4u) && !tbl.is_slot_parked(0u),
          "parked detection exact");

    float y[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    const float x[4] = {2.0f, 2.0f, 2.0f, 2.0f};
    for (size_t r = 0; r < 4; ++r) {
        const FakeDesc* d = tbl.row_table[r];
        if (!d) continue;  // parked: base untouched
        y[r] += static_cast<float>(d->a_val) * x[r] * static_cast<float>(d->b_val) * d->scale;
    }
    check(y[0] == 16.0f, "row 0 applied adapter A only");
    check(y[1] == 10.0f, "row 1 applied adapter B only");
    check(y[2] == 30.0f, "row 2 parked -> base bit-exact untouched");
    check(y[3] == 26.0f, "row 3 applied adapter C only");

    // Stable table address guard (0 extra HIP graph keys).
    w146c::StableTableAddressGuard guard{0xCAFE0000ULL, true};
    check(guard.check_reuse(0xCAFE0000ULL, true), "same addr + synced => reuse ok");
    check(!guard.check_reuse(0xCAFE0040ULL, true), "changed addr => fail-closed recapture");
    check(!guard.check_reuse(0xCAFE0000ULL, false), "unsynced H2D => fail-closed");

    // CPOL bit contract check: slc=1, glc=0, dlc=0 -> 0b100 (vs builtin NT = 0b101).
    check(w146c::gfx1100_cpol_bits(false, false, false) == 0u, "plain = 0b000");
    check(w146c::gfx1100_cpol_bits(false, true, false) == 2u, "glc = 0b010");
    check(w146c::gfx1100_cpol_bits(true, false, false) == 4u, "slc-only = 0b100");
    check(w146c::gfx1100_cpol_bits(true, false, true) == 5u, "slc+dlc (builtin NT) = 0b101");
}

// -----------------------------------------------------------------------------
// Pillar 4: Settings registry verification (all 3 flags default "0")
// -----------------------------------------------------------------------------
static void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    for (const auto& s : reg) {
        const bool inserted = seen.insert(s.name).second;
        if (!inserted) {
            std::fprintf(stderr, "[FAIL] duplicate setting name: %s\n", s.name);
            std::abort();
        }
    }
    for (const char* name : {
             "NEFON_MOE_GLOBAL_COLD_SELECTOR",
             "NEFON_B4_VCACHE_RCU_HUGEPAGE",
             "NEFON_B4_LORA_INT8_L2_MALL_BYPASS",
         }) {
        const auto* spec = hf::settings::find_spec(name);
        check(spec != nullptr, "new flag must exist in settings_registry");
        check(spec->type == hf::settings::Type::Bool, "new flag must be Bool");
        check(std::string(spec->default_value) == "0", "new flag must default to \"0\"");
    }
    std::printf("[w146c] settings_registry ok: total=%zu (3 new default-\"0\" flags, 0 dupes)\n",
                reg.size());
}

int main() {
    test_global_cold_synthetic_and_fail_closed();
    test_global_cold_real_13waves();
    test_hugepage_raii_and_slab();
    test_per_row_int8_lora_64b_and_cpol();
    test_settings_registry();
    std::printf("[PASS] test_w146_c_global_cold_huge_rcu_l2_lora_cpu: %d checks passed!\n", g_checks);
    return 0;
}
