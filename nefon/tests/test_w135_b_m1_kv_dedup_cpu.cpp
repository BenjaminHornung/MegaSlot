#include "nemochonk_w135_b_m1_kv_dedup.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace w135b = hf::nemochonk::w135b;

#define CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            return 1; \
        } \
    } while (0)

static w135b::M1KvDedupSimRow make_row(std::vector<int32_t> indices,
                                       uint32_t seed, int slot, int draft) {
    (void)seed;
    (void)slot;
    (void)draft;
    w135b::M1KvDedupSimRow row;
    row.indices = std::move(indices);
    row.physical = row.indices;
    row.valid.resize(row.indices.size());
    for (std::size_t i = 0; i < row.indices.size(); ++i) {
        // Keep a deterministic invalid subset so the simulation also checks
        // that invalid entries are never fetched or written.
        row.valid[i] = (static_cast<uint32_t>(row.indices[i]) % 17u) != 0u ? 1u : 0u;
    }
    return row;
}

static w135b::M1KvDedupSimPacket make_packet(int B, int K, int topk,
                                             int overlap_pct, bool sorted,
                                             uint32_t seed) {
    w135b::M1KvDedupSimPacket p;
    p.B = B;
    p.row_off.resize(static_cast<std::size_t>(B));
    p.slot_dk.assign(static_cast<std::size_t>(B), K);
    p.row_k_idx.clear();
    p.rows.clear();
    int M = 0;
    for (int b = 0; b < B; ++b) {
        p.row_off[static_cast<std::size_t>(b)] = M;
        p.row_k_idx.push_back(0);
        ++M;
        std::vector<int32_t> root;
        root.reserve(static_cast<std::size_t>(topk));
        for (int i = 0; i < topk; ++i) {
            const uint32_t idx = (static_cast<uint32_t>(i) * 37u +
                                  static_cast<uint32_t>(b) * 101u + seed * 13u) & 4095u;
            root.push_back(static_cast<int32_t>(idx));
        }
        std::mt19937 rng(seed + static_cast<uint32_t>(b) * 1000u);
        if (sorted) std::sort(root.begin(), root.end());
        else std::shuffle(root.begin(), root.end(), rng);
        p.rows.push_back(make_row(root, seed, b, 0));

        for (int k = 1; k <= K; ++k) {
            p.row_k_idx.push_back(k);
            ++M;
            std::vector<int32_t> draft;
            draft.reserve(static_cast<std::size_t>(topk));
            const int overlap = topk * overlap_pct / 100;
            for (int i = 0; i < overlap; ++i) draft.push_back(root[static_cast<std::size_t>(i)]);
            for (int i = overlap; i < topk; ++i) {
                const uint32_t novel = 4096u +
                    ((static_cast<uint32_t>(k) * static_cast<uint32_t>(topk) +
                      static_cast<uint32_t>(i) + static_cast<uint32_t>(b) * 17u + seed) & 4095u);
                draft.push_back(static_cast<int32_t>(novel));
            }
            std::mt19937 draft_rng(seed + static_cast<uint32_t>(k) * 10000u +
                                   static_cast<uint32_t>(b) * 1000u);
            if (sorted) std::sort(draft.begin(), draft.end());
            else std::shuffle(draft.begin(), draft.end(), draft_rng);
            p.rows.push_back(make_row(draft, seed, b, k));
        }
    }
    return p;
}

static int test_hash_table() {
    w135b::M1KvDedupHashTable h;
    h.clear();
    CHECK(h.size() == 0, "hash table starts empty");
    uint16_t pos = 0;
    CHECK(!h.lookup(123, pos), "empty lookup is a miss");
    CHECK(h.insert(123, 7), "insert first key");
    CHECK(h.contains(123), "inserted key is found");
    CHECK(h.lookup(123, pos) && pos == 7, "lookup returns first position");
    CHECK(!h.insert(123, 9), "duplicate key is rejected");
    CHECK(h.lookup(123, pos) && pos == 7, "duplicate keeps first position");
    CHECK(!h.contains(124), "absent key has no false hit");

    // Force many collisions in the low 12 bits.  Open addressing must retain
    // every key and every position.
    for (uint32_t i = 0; i < 2048; ++i) {
        CHECK(h.insert(i * 4096u, static_cast<uint16_t>(i)), "colliding insert");
    }
    for (uint32_t i = 0; i < 2048; ++i) {
        CHECK(h.lookup(i * 4096u, pos) && pos == static_cast<uint16_t>(i),
              "colliding lookup lost a key");
    }
    CHECK(h.size() == 2049, "colliding inserts all retained");
    CHECK(!h.contains(4097), "no false hit after collisions");

    w135b::M1KvDedupHashTable full;
    full.clear();
    for (uint32_t i = 0; i < w135b::kM1KvDedupHashSlots; ++i) {
        CHECK(full.insert(i, static_cast<uint16_t>(i)), "fill table");
    }
    CHECK(full.size() == w135b::kM1KvDedupHashSlots, "full table size");
    CHECK(!full.insert(4096, 1), "full table rejects new key");
    return 0;
}

static int test_registry_and_eligibility() {
    std::set<std::string> names;
    for (const auto& s : hf::settings::registry()) {
        CHECK(names.insert(s.name).second, "duplicate settings registry name");
    }
    bool found = false;
    for (const auto& s : hf::settings::registry()) {
        if (std::string(s.name) == "NEFON_B4_M1_KV_DEDUP") {
            found = true;
            CHECK(s.type == hf::settings::Type::Bool, "dedup flag is Bool");
            CHECK(std::string(s.default_value) == "0", "dedup flag defaults to 0");
        }
    }
    CHECK(found, "dedup flag is registered");

    CHECK(w135b::m1_kv_dedup_eligible(true, true, true, 2048), "eligible fast path");
    CHECK(!w135b::m1_kv_dedup_eligible(false, true, true, 2048), "all_m=false fails closed");
    CHECK(!w135b::m1_kv_dedup_eligible(true, false, true, 2048), "stash disabled fails closed");
    CHECK(!w135b::m1_kv_dedup_eligible(true, true, false, 2048), "missing stash fails closed");
    CHECK(!w135b::m1_kv_dedup_eligible(true, true, true, 0), "zero topk fails closed");
    CHECK(!w135b::m1_kv_dedup_eligible(true, true, true, 2049), "topk>2048 fails closed");
    return 0;
}

static int test_duplicate_keys_and_invalid_rows() {
    // Duplicate physical key in root row: both positions have identical bytes for
    // the same phys row, so either stored pos yields TVD=0. Draft must hit.
    w135b::M1KvDedupSimPacket p;
    p.B = 1;
    p.row_off = {0};
    p.slot_dk = {1};
    p.row_k_idx = {0, 1};
    w135b::M1KvDedupSimRow root;
    root.indices = {10, 10, 20, 30};  // duplicate phys key 10
    root.physical = {10, 10, 20, 30};
    root.valid = {1, 1, 1, 1};
    w135b::M1KvDedupSimRow draft;
    draft.indices = {10, 20, 30, 40};
    draft.physical = {10, 20, 30, 40};
    draft.valid = {1, 1, 1, 1};
    p.rows = {root, draft};
    const auto r = w135b::simulate_m1_kv_dedup_v2(p, 42);
    CHECK(r.packet_valid, "duplicate-key packet valid");
    CHECK(r.output_equal, "duplicate-key output byte-identical to legacy");
    CHECK(r.hits == 3, "duplicate-key draft hits 10,20,30");
    CHECK(r.misses == 1, "duplicate-key draft misses 40");

    // Invalid rows: invalid entries must not be fetched/written and must not
    // affect valid-entry output equality.
    w135b::M1KvDedupSimPacket p2;
    p2.B = 1;
    p2.row_off = {0};
    p2.slot_dk = {1};
    p2.row_k_idx = {0, 1};
    w135b::M1KvDedupSimRow root2;
    root2.indices = {1, 2, 3, 4};
    root2.physical = {1, 2, 3, 4};
    root2.valid = {1, 0, 1, 0};
    w135b::M1KvDedupSimRow draft2;
    draft2.indices = {1, 2, 3, 5};
    draft2.physical = {1, 2, 3, 5};
    draft2.valid = {1, 1, 0, 1}; // phys 2 invalid in root but valid in draft -> miss+PCIe
    p2.rows = {root2, draft2};
    const auto r2 = w135b::simulate_m1_kv_dedup_v2(p2, 7);
    CHECK(r2.packet_valid, "invalid-row packet valid");
    CHECK(r2.output_equal, "invalid-row output byte-identical to legacy");
    CHECK(r2.hits == 1, "only phys 1 hits (phys 3 invalid in draft, phys 2 not in root hash)");
    CHECK(r2.misses == 2, "phys 2 and 5 miss");

    // Invalid packet structure fails closed.
    w135b::M1KvDedupSimPacket bad;
    bad.B = 1;
    bad.row_off = {0};
    bad.slot_dk = {1};
    bad.row_k_idx = {0, 2}; // wrong k_idx
    bad.rows = {root, draft};
    const auto rb = w135b::simulate_m1_kv_dedup_v2(bad, 0);
    CHECK(!rb.packet_valid, "bad row_k_idx fails closed");

    w135b::M1KvDedupSimPacket bad2;
    bad2.B = 1;
    bad2.row_off = {0};
    bad2.slot_dk = {2}; // dk extends past rows
    bad2.row_k_idx = {0, 1};
    bad2.rows = {root, draft};
    const auto rb2 = w135b::simulate_m1_kv_dedup_v2(bad2, 0);
    CHECK(!rb2.packet_valid, "bad dk fails closed");
    return 0;
}

static int test_simulation() {
    uint64_t total_naive = 0, total_dedup = 0, total_hits = 0, total_misses = 0;
    uint64_t overlap_naive = 0, overlap_dedup = 0, overlap_hits = 0, overlap_misses = 0;
    uint64_t b4k3_naive = 0, b4k3_dedup = 0, b4k3_hits = 0, b4k3_misses = 0;
    uint64_t b4k3_overlap_naive = 0, b4k3_overlap_dedup = 0, b4k3_overlap_hits = 0, b4k3_overlap_misses = 0;
    int overlap_cases = 0, zero_overlap_cases = 0, sorted_cases = 0, unsorted_cases = 0;
    std::set<int> seen_B;
    std::set<int> seen_K;
    for (uint32_t seed = 0; seed < 64; ++seed) {
        const int B = 1 + static_cast<int>(seed % 4);
        const int K = static_cast<int>((seed / 4) % 4);
        seen_B.insert(B);
        seen_K.insert(K);
        const int overlap = (seed % 3 == 0) ? 80 + static_cast<int>((seed / 3) % 16) : 0;
        const bool sorted = (seed % 2) == 0;
        auto p = make_packet(B, K, 2048, overlap, sorted, seed);
        const auto r = w135b::simulate_m1_kv_dedup_v2(p, seed);
        const auto legacy = w135b::simulate_m1_legacy_gather(p, seed);
        CHECK(r.packet_valid, "simulation packet valid");
        CHECK(r.output_equal, "v2 output is byte-identical to legacy gather");
        CHECK(legacy.packet_valid, "legacy packet valid");
        CHECK(r.naive_pcie_bytes == legacy.naive_pcie_bytes, "naive bytes match legacy");
        CHECK(r.naive_pcie_bytes == r.valid_entries * 256, "naive byte count");
        CHECK(r.dedup_pcie_bytes <= r.naive_pcie_bytes, "dedup never increases PCIe bytes");
        CHECK(r.bytes_saved() == r.hits * 256, "saved bytes equal exact hits");
        CHECK(r.hits + r.misses <= r.valid_entries, "draft hit/miss accounting");
        if (K == 0) {
            CHECK(r.hits == 0 && r.dedup_pcie_bytes == r.naive_pcie_bytes,
                  "slot_dk=0 performs no draft work");
        }
        if (overlap == 0 && K > 0) {
            CHECK(r.hits == 0, "zero overlap has zero hits");
            ++zero_overlap_cases;
        }
        if (overlap > 0) {
            ++overlap_cases;
            overlap_naive += r.naive_pcie_bytes;
            overlap_dedup += r.dedup_pcie_bytes;
            overlap_hits += r.hits;
            overlap_misses += r.misses;
        }
        if (B == 4 && K == 3) {
            b4k3_naive += r.naive_pcie_bytes;
            b4k3_dedup += r.dedup_pcie_bytes;
            b4k3_hits += r.hits;
            b4k3_misses += r.misses;
        }
        if (B == 4 && K == 3 && overlap > 0) {
            b4k3_overlap_naive += r.naive_pcie_bytes;
            b4k3_overlap_dedup += r.dedup_pcie_bytes;
            b4k3_overlap_hits += r.hits;
            b4k3_overlap_misses += r.misses;
        }
        if (sorted) ++sorted_cases;
        else ++unsorted_cases;
        total_naive += r.naive_pcie_bytes;
        total_dedup += r.dedup_pcie_bytes;
        total_hits += r.hits;
        total_misses += r.misses;
    }
    CHECK(seen_B.size() == 4 && *seen_B.begin() == 1 && *seen_B.rbegin() == 4, "B=1..4 covered");
    CHECK(seen_K.size() == 4 && *seen_K.begin() == 0 && *seen_K.rbegin() == 3, "K=0..3 covered");
    CHECK(total_naive > 0, "simulation has traffic");
    CHECK(total_hits > 0, "simulation has dedup hits");
    CHECK(overlap_cases > 0 && zero_overlap_cases > 0, "both overlap regimes tested");
    CHECK(sorted_cases == 32 && unsorted_cases == 32, "sorted and unsorted cases tested");
    const double reduction = 100.0 * (1.0 - static_cast<double>(total_dedup) /
                                           static_cast<double>(total_naive));
    std::printf("simulation: 64 seeds, B=1..4, K=0..3, overlap=0/80..95%%, sorted+unsorted\n");
    const double overlap_reduction = overlap_naive == 0 ? 0.0 :
        100.0 * (1.0 - static_cast<double>(overlap_dedup) / static_cast<double>(overlap_naive));
    std::printf("overlap-only: hits=%llu misses=%llu naive=%llu B dedup=%llu B reduction=%.3f%%\n",
                static_cast<unsigned long long>(overlap_hits),
                static_cast<unsigned long long>(overlap_misses),
                static_cast<unsigned long long>(overlap_naive),
                static_cast<unsigned long long>(overlap_dedup), overlap_reduction);
    const double b4k3_reduction = b4k3_naive == 0 ? 0.0 :
        100.0 * (1.0 - static_cast<double>(b4k3_dedup) / static_cast<double>(b4k3_naive));
    std::printf("B=4,K=3: hits=%llu misses=%llu naive=%llu B dedup=%llu B reduction=%.3f%%\n",
                static_cast<unsigned long long>(b4k3_hits),
                static_cast<unsigned long long>(b4k3_misses),
                static_cast<unsigned long long>(b4k3_naive),
                static_cast<unsigned long long>(b4k3_dedup), b4k3_reduction);
    const double b4k3_overlap_reduction = b4k3_overlap_naive == 0 ? 0.0 :
        100.0 * (1.0 - static_cast<double>(b4k3_overlap_dedup) /
                   static_cast<double>(b4k3_overlap_naive));
    std::printf("B=4,K=3,overlap>0: hits=%llu misses=%llu naive=%llu B dedup=%llu B reduction=%.3f%%\n",
                static_cast<unsigned long long>(b4k3_overlap_hits),
                static_cast<unsigned long long>(b4k3_overlap_misses),
                static_cast<unsigned long long>(b4k3_overlap_naive),
                static_cast<unsigned long long>(b4k3_overlap_dedup), b4k3_overlap_reduction);
    std::printf("simulation: hits=%llu misses=%llu naive=%llu B dedup=%llu B saved=%llu B reduction=%.3f%%\n",
                static_cast<unsigned long long>(total_hits),
                static_cast<unsigned long long>(total_misses),
                static_cast<unsigned long long>(total_naive),
                static_cast<unsigned long long>(total_dedup),
                static_cast<unsigned long long>(total_naive - total_dedup), reduction);

    auto bad = make_packet(1, 1, 2049, 90, true, 999);
    const auto br = w135b::simulate_m1_kv_dedup_v2(bad, 999);
    CHECK(!br.packet_valid, "topk>2048 fails closed in simulation");
    return 0;
}

int main() {
    CHECK(w135b::kM1KvDedupV2MaxSlots == 4, "v2 max slots is 4");
    CHECK(w135b::kM1KvDedupV2HashBytes == 131072, "v2 hash table is 128 KiB (4*4096*8)");
    CHECK(w135b::kM1KvDedupV2LdsBytes == 0, "v2 uses 0 B LDS");
    CHECK(w135b::kM1KvDedupV2ArenaExtraBytes == 0, "v2 adds 0 B arena VRAM");
    CHECK(w135b::kM1KvDedupHashBytes == 32768, "per-slot hash is 32 KiB");
    if (test_hash_table() != 0) return 1;
    if (test_registry_and_eligibility() != 0) return 1;
    if (test_duplicate_keys_and_invalid_rows() != 0) return 1;
    if (test_simulation() != 0) return 1;
    std::printf("test_w135_b_m1_kv_dedup_cpu: PASS\n");
    return 0;
}
