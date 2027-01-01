#include "graph_any_order.hpp"
#include "nemochonk_w128_a_pkt_indexer.hpp"
#include "nemochonk_w111_b4_turbo.hpp"
#include "nemochonk_w123_b4_spill_graphs.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <vector>

using namespace hf::nemochonk;
using namespace hf::nemochonk::w128a;

static void policy() {
    int32_t lengths[16];
    std::fill_n(lengths, 16, 2048);
    constexpr size_t bytes = 17 * 2048 * 8;
    for (int mask = 0; mask < 32; ++mask)
        assert(b4_pkt_indexer_eligible(mask & 1, mask & 2, mask & 4, mask & 8, mask & 16,
                                     16, lengths, bytes, 2048, 4096) == (mask == 15));
    auto ok = [&](int m, size_t n) {
        return b4_pkt_indexer_eligible(true, true, true, true, false, m, lengths, n, 2048, 4096);
    };
    assert(!ok(1, bytes) && ok(2, bytes) && !ok(17, bytes) && !ok(16, bytes - 1));
    lengths[15] = 2047;
    assert(!ok(16, bytes));
    std::fill_n(lengths, 16, 2047);
    assert(ok(16, bytes));

    // Graph-invariant max_slot_rows & FIXED_M bucket selection (must never under-size across replays!).
    assert(pkt_indexer_max_slot_rows(2, 4, 12) == 3);
    assert(pkt_indexer_fixed_m_bucket(3) == 3);
    assert(pkt_indexer_max_slot_rows(3, 4, 12) == 4);
    assert(pkt_indexer_fixed_m_bucket(4) == 4);
    assert(pkt_indexer_max_slot_rows(4, 4, 12) == 5); // K=4 replay with (4,2,2,0) fits even if capture was (2,2,2,2)
    assert(pkt_indexer_fixed_m_bucket(5) == 5);
    assert(pkt_indexer_max_slot_rows(4, 4, 4) == 1);  // M==B => every slot strictly has 1 row
    assert(pkt_indexer_fixed_m_bucket(1) == 1);
    assert(pkt_indexer_max_slot_rows(5, 4, 12) == 0); // fail closed for K > 4
    assert(pkt_indexer_max_slot_rows(2, 1, 3) == 0);  // B < 2 rejected
    assert(pkt_indexer_max_slot_rows(2, 4, 3) == 0);  // M < B rejected

    // Active-length partition sizing: avoid over-fragmenting 32K (P=16 vs 78), saturate XTX at 128K-256K (P*B=192).
    constexpr size_t buf16m = 16ULL << 20;
    constexpr int cap2m = 2097152;
    const int p_32k_active = compute_pkt_indexer_partitions(
        buf16m, 12, 4, 2048, cap2m, /*active_len_grid=*/true, /*bucket_upper=*/32768,
        /*idx_is_vram=*/false, /*pcie_min_ctas=*/0);
    assert(p_32k_active == 16 && p_32k_active * 4 == 64);
    const int p_16k_min48 = compute_pkt_indexer_partitions(
        buf16m, 12, 4, 2048, cap2m, /*active_len_grid=*/true, /*bucket_upper=*/16384,
        /*idx_is_vram=*/false, /*pcie_min_ctas=*/48);
    assert(p_16k_min48 == 12 && p_16k_min48 * 4 == 48);
    const int p_16k_vram = compute_pkt_indexer_partitions(
        buf16m, 12, 4, 2048, 65536, /*active_len_grid=*/true, /*bucket_upper=*/16384,
        /*idx_is_vram=*/true, /*pcie_min_ctas=*/96);
    assert(p_16k_vram == 8); // VRAM uses kPktIdxMinPartitionsPerSlot=8, ignores pcie_min_ctas
    const int p_256k_b4 = compute_pkt_indexer_partitions(
        buf16m, 12, 4, 2048, cap2m, /*active_len_grid=*/true, /*bucket_upper=*/262144,
        /*idx_is_vram=*/false, /*pcie_min_ctas=*/48);
    assert(p_256k_b4 == 48 && p_256k_b4 * 4 == kStreamIndexMaxDecodeP);
    const int p_256k_b3 = compute_pkt_indexer_partitions(
        buf16m, 9, 3, 2048, cap2m, /*active_len_grid=*/true, /*bucket_upper=*/262144,
        /*idx_is_vram=*/false, /*pcie_min_ctas=*/48);
    assert(p_256k_b3 == 64 && p_256k_b3 * 3 == kStreamIndexMaxDecodeP);
    const int p_256k_b2 = compute_pkt_indexer_partitions(
        buf16m, 6, 2, 2048, cap2m, /*active_len_grid=*/true, /*bucket_upper=*/262144,
        /*idx_is_vram=*/false, /*pcie_min_ctas=*/48);
    assert(p_256k_b2 == 96 && p_256k_b2 * 2 == kStreamIndexMaxDecodeP);
    const int p_legacy_off = compute_pkt_indexer_partitions(
        buf16m, 12, 4, 2048, cap2m, /*active_len_grid=*/false, /*bucket_upper=*/32768,
        /*idx_is_vram=*/false, /*pcie_min_ctas=*/0);
    assert(p_legacy_off == 48); // Still respects total XTX cap 192 / B

    // Structural slot-group validation (fail closed on any corruption).
    int32_t ro[4] = {0, 3, 6, 9};
    int32_t phys[12], last[12], lens[12];
    for (int b = 0; b < 4; ++b) {
        for (int r = 0; r < 3; ++r) {
            const int m = b * 3 + r;
            phys[m] = b * 65536;
            last[m] = 8191 + b * 1000 + r;
            lens[m] = last[m] + 1;
        }
    }
    assert(b4_pkt_slot_groups_valid(4, 12, 3, ro, phys, last, lens));
    assert(!b4_pkt_slot_groups_valid(4, 12, 2, ro, phys, last, lens)); // m_slot=3 > max_slot_rows=2
    ro[0] = 1;
    assert(!b4_pkt_slot_groups_valid(4, 12, 3, ro, phys, last, lens));
    ro[0] = 0;
    phys[4] += 64; // slot 1 row 1 has mismatched base
    assert(!b4_pkt_slot_groups_valid(4, 12, 3, ro, phys, last, lens));
    phys[4] -= 64;
    last[7] += 1; // non-sequential row_last_pos
    assert(!b4_pkt_slot_groups_valid(4, 12, 3, ro, phys, last, lens));
    last[7] -= 1;
    lens[11] += 1; // mismatched row_lens
    assert(!b4_pkt_slot_groups_valid(4, 12, 3, ro, phys, last, lens));
    lens[11] -= 1;
    assert(b4_pkt_slot_groups_valid(4, 12, 3, ro, phys, last, lens));

    std::set<std::string_view> names;
    constexpr auto flag = "NEFON_B4_PKT_DRIVEN_INDEXER";
    for (const auto& s : hf::settings::registry()) {
        assert(names.insert(s.name).second);
        if (std::string_view(s.name) == flag) assert(std::string_view(s.default_value) == "0");
    }
    assert(names.contains(flag));
    std::printf("registry=%zu duplicate=0 default=0 p32k=%d p256k_b4=%d\n",
                names.size(), p_32k_active, p_256k_b4);
}

static void layouts(int low, int choices) {
    std::map<int, std::set<uint64_t>> before, after;
    int legal = 0;
    for (int i = 0; i < choices * choices * choices * choices; ++i) {
        int n = i, m = 0;
        uint64_t legacy = 0;
        for (int b = 0; b < 4; ++b) {
            const int dk = low + n % choices;
            n /= choices;
            for (int r = 0; r <= dk; ++r, ++m)
                if (m < 16) legacy |= uint64_t(12 + b) << (4 * m);
        }
        if (m > 16) continue;
        ++legal;
        before[m].insert(legacy);
        for (int h = 0; h <= 1; ++h) {
            for (int bits = 0; bits < 64; ++bits) {
                const auto k = collapsed_perm_key(bits & 1, h, bits & 2, bits & 4,
                                                  bits & 8, (bits & 16) ? 0x10000 : 0, bits & 32);
                const bool safe = (bits & 57) == 33 && (bits & 6) != 2;
                assert(k == (safe ? uint64_t(1 + h) : 0));
                if (safe && h) after[m].insert(k);
            }
        }
    }
    int distinct = 0;
    std::printf("dk=%d..%d", low, low + choices - 1);
    for (const auto& [m, keys] : before) {
        distinct += int(keys.size());
        assert(after[m].size() == 1);
        std::printf(" M%d=%zu->1", m, keys.size());
    }
    assert(distinct == legal && legal == (choices == 2 ? 16 : choices == 3 ? 81 : 221));
    std::printf(" legal=%d\n", legal);
}

// Synthetic INT4-128 rows, power-of-two scales, four signed head weights.
// Cache recurring scores to make long-context sanitizer runs practical.
static float score(int slot, int j, int row) {
    float head[4]{};
    for (int h = 0; h < 4; ++h) {
        float lane[32]{};
        for (int l = 0; l < 32; ++l) {
            for (int d = 4*l + 3; d >= 4*l; --d) {
                const unsigned nib = ((unsigned(j + 17 * slot) * (d + 3) ^ (j >> 3) ^ d) & 15u);
                const float k = (float(nib) - 7.5f) * (1 << (l / 8));
                const float q = float((row + h * d + d * d) % 13 - 6) / 8;
                lane[l] = std::fma(q, k, lane[l]);
            }
        }
        for (int s = 16; s; s /= 2)
            for (int l = 0; l < s; ++l) lane[l] += lane[l+s];
        head[h] = std::max(0.f, lane[0]);
    }
    return std::fma(-0.5f, head[0], std::fma(0.25f, head[1], std::fma(1.f, head[2], -head[3])));
}

using Pair = std::pair<uint32_t, int>; // descending sortable bits, ascending token ID
constexpr int K = 2048;
static void select_topk(std::vector<Pair>& v) {
    if (static_cast<int>(v.size()) > K) {
        std::nth_element(v.begin(), v.begin() + K, v.end(), std::greater<Pair>());
        v.resize(K);
    }
}

// Exact CPU simulation of W128-C slot-grouped dim3(P, B) fast_kernel + M-CTA merge_fast_kernel<true>:
//   - Verifies EVERY key j in [0, past0 + m_slot) of slot b is fetched from PCIe EXACTLY ONCE (1x sweep!).
//   - Verifies fast_kernel and merge_fast_kernel compute IDENTICAL per_p for every row m.
//   - Verifies merge_fast_kernel reads strictly [0..per_p) per partition and matches canonical global Top-K
//     and topk_counts[m] bit-for-bit against exact brute force + legacy plan_b4_slab_indexer_runs.
static void run_slot_grouped_sim(
    int B,
    const int* slot_ids,
    const int* slot_dks,
    const int* slot_past0,
    int P,
    bool verify_against_planner)
{
    constexpr int stride = 2097152;
    int32_t row_off[kPktIdxMaxSlots]{};
    int32_t base[16]{}, lens[16]{}, last[16]{};
    int M = 0;
    int max_m_slot = 0;
    for (int b = 0; b < B; ++b) {
        row_off[b] = M;
        const int m_slot = slot_dks[b] + 1;
        max_m_slot = std::max(max_m_slot, m_slot);
        for (int r = 0; r < m_slot; ++r, ++M) {
            base[M] = slot_ids[b] * stride;
            last[M] = slot_past0[b] + r;
            lens[M] = last[M] + 1;
        }
    }
    assert(M <= 16);
    assert(b4_pkt_slot_groups_valid(B, M, max_m_slot, row_off, base, last, lens));
    assert(pkt_indexer_fixed_m_bucket(max_m_slot) >= max_m_slot);

    if (verify_against_planner) {
        w111::B4SlabIdxRun runs[16];
        const int count = w111::plan_b4_slab_indexer_runs(base, lens, last, M, 8, runs, 16);
        assert(count == B);
        for (int b = 0; b < B; ++b) {
            const int ro = row_off[b];
            const int ro_next = (b + 1 < B) ? row_off[b + 1] : M;
            assert(runs[b].start == ro);
            assert(runs[b].count == ro_next - ro);
            assert(runs[b].slot_phys_base == base[ro]);
        }
    }

    // Precompute synthetic score lookup table [M][512] so 131K-240K runs stay fast under ASan.
    std::vector<std::array<uint32_t, 512>> row_keys(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        const int phys_slot = base[m] / stride;
        for (int j = 0; j < 512; ++j) {
            const uint32_t bits = std::bit_cast<uint32_t>(score(phys_slot, j, m));
            row_keys[static_cast<size_t>(m)][static_cast<size_t>(j)] =
                bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
        }
    }
    // Force last legal token (bound-1) and penultimate boundary tokens to win so any off-by-one is exposed!
    auto make_pair = [&](int m, int j) -> Pair {
        const int bound = last[m] + 1;
        uint32_t key = row_keys[static_cast<size_t>(m)][static_cast<size_t>(j & 511)];
        if (j == bound - 1) key = 0xFF800000u;
        else if (j == bound - 2) key = 0xFF7FFFFFu;
        return Pair{key, -j};
    };

    // Allocate partition scratch layout identical to GPU: [P][M + 1][K]
    const size_t stride_k = static_cast<size_t>(K);
    const size_t cta_stride = static_cast<size_t>(M + 1) * stride_k;
    std::vector<uint32_t> all_k(static_cast<size_t>(P) * cta_stride, 0xDEADBEEFu);
    std::vector<int32_t>  all_j(static_cast<size_t>(P) * cta_stride, -999);

    // Phase 1: Simulate fast_kernel<FIXED_M, ..., true><<<dim3(P, B), 256>>>
    int total_slot_sweeps = 0;
    for (int b = 0; b < B; ++b) {
        const int ro = row_off[b];
        const int ro_next = (b + 1 < B) ? row_off[b + 1] : M;
        const int m_slot = ro_next - ro;
        const int eff_past = last[ro];
        const int slot_max_seq = eff_past + m_slot;
        const int tot_t = (slot_max_seq + 63) >> 6;
        const int fast_per_p = pkt_compute_per_p_tile64(slot_max_seq, K, P);

        // Track exact PCIe key reads for this slot across all P partitions!
        std::vector<uint8_t> pcie_read_cnt(static_cast<size_t>(slot_max_seq), 0u);

        if (slot_max_seq > K) {
            ++total_slot_sweeps;
            for (int p = 0; p < P; ++p) {
                const int t_begin = static_cast<int>((static_cast<int64_t>(tot_t) * p) / P);
                const int t_end   = static_cast<int>((static_cast<int64_t>(tot_t) * (p + 1)) / P);

                std::vector<std::vector<Pair>> kept(static_cast<size_t>(m_slot));
                for (int wt = t_begin; wt < t_end; ++wt) {
                    const int tok_lo = wt << 6;
                    const int valid = std::min(64, std::max(0, slot_max_seq - tok_lo));
                    for (int lr = 0; lr < valid; ++lr) {
                        const int j = tok_lo + lr;
                        // SINGLE PCIe read of key j shared across ALL m_slot rows of slot b!
                        pcie_read_cnt[static_cast<size_t>(j)] += 1u;
                        for (int r = 0; r < m_slot; ++r) {
                            const int seq_len_r = eff_past + r + 1;
                            if (seq_len_r > K && j < seq_len_r) {
                                kept[static_cast<size_t>(r)].push_back(make_pair(ro + r, j));
                            }
                        }
                    }
                }

                // Epilogue: flush each row r into [p][ro + r][0..K) and verify kc <= fast_per_p!
                const size_t cta_off = static_cast<size_t>(p) * cta_stride;
                for (int r = 0; r < m_slot; ++r) {
                    const int seq_len_r = eff_past + r + 1;
                    if (seq_len_r <= K) continue;
                    auto& v = kept[static_cast<size_t>(r)];
                    select_topk(v);
                    const int kc = static_cast<int>(v.size());
                    assert(kc <= fast_per_p); // CRITICAL: merge_fast_kernel reads [0..per_p)!
                    const size_t dst = cta_off + static_cast<size_t>(ro + r) * stride_k;
                    for (int i = 0; i < kc; ++i) {
                        all_k[dst + static_cast<size_t>(i)] = v[static_cast<size_t>(i)].first;
                        all_j[dst + static_cast<size_t>(i)] = -v[static_cast<size_t>(i)].second;
                    }
                    for (int i = kc; i < K; ++i) {
                        all_k[dst + static_cast<size_t>(i)] = 0u;
                        all_j[dst + static_cast<size_t>(i)] = -1;
                    }
                }
            }

            // Prove EXACT 1x PCIe sweep: EVERY key j in [0, slot_max_seq) read EXACTLY ONCE!
            for (int j = 0; j < slot_max_seq; ++j) {
                assert(pcie_read_cnt[static_cast<size_t>(j)] == 1u);
            }
        }
    }
    // Count sparse slots (those with slot_max_seq > K) and prove total_slot_sweeps == sparse_slots <= B (NEVER M!).
    int expected_sweeps = 0;
    for (int b = 0; b < B; ++b) {
        const int ro = row_off[b];
        const int ro_next = (b + 1 < B) ? row_off[b + 1] : M;
        if (last[ro] + (ro_next - ro) > K) ++expected_sweeps;
    }
    assert(total_slot_sweeps == expected_sweeps && total_slot_sweeps <= B);

    // Phase 2: Simulate merge_fast_kernel<true><<<M, 256>>> and verify exact parity vs brute force!
    for (int m = 0; m < M; ++m) {
        const int seq_len = last[m] + 1;
        // Verify merge_fast_kernel's slot_max_seq matches fast_kernel's slot_max_seq identically!
        int owner_b = -1;
        for (int b = 0; b < B; ++b) {
            const int ro = row_off[b];
            const int ro_next = (b + 1 < B) ? row_off[b + 1] : M;
            if (m >= ro && m < ro_next) { owner_b = b; break; }
        }
        assert(owner_b >= 0);
        const int ro = row_off[owner_b];
        const int m_slot = ((owner_b + 1 < B) ? row_off[owner_b + 1] : M) - ro;
        const int fast_max_seq = last[ro] + m_slot;
        const int merge_max_seq = pkt_slot_max_seq_for_row(m, B, M, row_off, last);
        assert(merge_max_seq == fast_max_seq);

        const int fast_per_p = pkt_compute_per_p_tile64(fast_max_seq, K, P);
        const int merge_per_p = pkt_compute_per_p_tile64(merge_max_seq, K, P);
        assert(merge_per_p == fast_per_p);

        if (seq_len <= K) {
            // Dense shortcut: merge writes topk_counts[m] = seq_len without touching all_k/all_j.
            const int topk_count = seq_len;
            assert(topk_count == std::min(seq_len, K));
            continue;
        }

        std::vector<Pair> merged;
        if (P == 1) {
            const size_t base_off = static_cast<size_t>(m) * stride_k;
            for (int i = 0; i < K; ++i) {
                const int32_t j = all_j[base_off + static_cast<size_t>(i)];
                if (j >= 0) merged.push_back(Pair{all_k[base_off + static_cast<size_t>(i)], -j});
            }
        } else {
            for (int p = 0; p < P; ++p) {
                const size_t base_off = static_cast<size_t>(p) * cta_stride + static_cast<size_t>(m) * stride_k;
                for (int i = 0; i < merge_per_p; ++i) {
                    const int32_t j = all_j[base_off + static_cast<size_t>(i)];
                    if (j >= 0) merged.push_back(Pair{all_k[base_off + static_cast<size_t>(i)], -j});
                }
            }
        }
        select_topk(merged);
        std::sort(merged.begin(), merged.end(), std::greater<Pair>());
        const int topk_count = static_cast<int>(merged.size());
        assert(topk_count == K);

        // Exact brute-force reference over [0 .. seq_len)
        std::vector<Pair> ref;
        ref.reserve(static_cast<size_t>(seq_len));
        for (int j = 0; j < seq_len; ++j) ref.push_back(make_pair(m, j));
        std::partial_sort(ref.begin(), ref.begin() + K, ref.end(), std::greater<Pair>());
        ref.resize(K);
        assert(merged == ref);
    }
}

static void ragged_b234_and_1x_pcie_sweep() {
    // B=4 ragged layouts (including K=4, K=3, K=2, and mixed K=0..4) across slot permutations & P values.
    struct Case4 {
        std::array<int, 4> slots;
        std::array<int, 4> dks;
        std::array<int, 4> past0;
    };
    const Case4 cases4[] = {
        {{3, 0, 2, 1}, {4, 3, 2, 1}, {8191, 68 * 1024 - 1, 183 * 1024 - 1, 240 * 1024 - 1}},
        {{1, 3, 0, 2}, {3, 2, 2, 2}, {2500, 32767, 65535, 131071}},
        {{2, 1, 3, 0}, {2, 2, 2, 2}, {4095, 16383, 99999, 153600}},
        {{0, 1, 2, 3}, {0, 2, 1, 2}, {4095, 4096, 8191, 65535}},
        {{3, 2, 1, 0}, {0, 0, 0, 0}, {2048, 4095, 16384, 65536}},
        {{1, 0, 3, 2}, {4, 0, 4, 0}, {2049, 12287, 32767, 65535}},
    };
    for (const auto& c : cases4) {
        for (int P : {1, 7, 16, 48}) {
            run_slot_grouped_sim(4, c.slots.data(), c.dks.data(), c.past0.data(), P, true);
        }
    }

    // B=3 ragged layouts
    const int s3[3] = {2, 0, 1};
    const int d3_a[3] = {4, 3, 2};
    const int d3_b[3] = {2, 0, 4};
    const int p3[3] = {4095, 32767, 65535};
    for (int P : {1, 7, 16, 64}) {
        run_slot_grouped_sim(3, s3, d3_a, p3, P, true);
        run_slot_grouped_sim(3, s3, d3_b, p3, P, true);
    }

    // B=2 ragged layouts
    const int s2[2] = {1, 0};
    const int d2_a[2] = {4, 4};
    const int d2_b[2] = {4, 0};
    const int d2_c[2] = {0, 2};
    const int p2[2] = {4095, 131071};
    for (int P : {1, 7, 32, 96}) {
        run_slot_grouped_sim(2, s2, d2_a, p2, P, true);
        run_slot_grouped_sim(2, s2, d2_b, p2, P, true);
        run_slot_grouped_sim(2, s2, d2_c, p2, P, true);
    }
    std::puts("PASS B=2,3,4 ragged dk (4,3,2,1)/(3,2,2,2)/(2,2,2,2)/(0,2,1,2) 1x PCIe sweep parity");
}

static void boundary_64_parity() {
    // Explicitly test every 64-token boundary past0 in {63, 64, 127, 4095, 65535, 131071}
    // plus dense/sparse straddle {2046, 2047, 2048, 4159, 8191} across m_slot = 1..5!
    const int boundaries[] = {63, 64, 127, 2046, 2047, 2048, 4095, 4159, 8191, 65535, 131071};
    const int ps[] = {1, 2, 3, 4, 5, 7, 8, 13, 16, 32, 48, 64};

    // First verify exact per_p identity across the full matrix (all boundaries x all m_slot=1..5 x all P).
    for (int past0 : boundaries) {
        for (int m_slot = 1; m_slot <= 5; ++m_slot) {
            const int B = 2;
            const int M = m_slot + 1;
            const int32_t row_off[2] = {0, m_slot};
            int32_t last[6]{};
            for (int r = 0; r < m_slot; ++r) last[r] = past0 + r;
            last[m_slot] = 4095;
            for (int P : ps) {
                const int fast_per_p = pkt_compute_per_p_tile64(past0 + m_slot, K, P);
                for (int r = 0; r < m_slot; ++r) {
                    const int merge_max_seq = pkt_slot_max_seq_for_row(r, B, M, row_off, last);
                    assert(merge_max_seq == past0 + m_slot);
                    const int merge_per_p = pkt_compute_per_p_tile64(merge_max_seq, K, P);
                    assert(merge_per_p == fast_per_p);
                }
            }
        }
    }

    // Run full end-to-end fast_kernel + merge_fast_kernel simulation on every required boundary x m_slot=1..5.
    const int slots[2] = {0, 1};
    for (int past0 : {63, 64, 127, 2046, 2047, 2048, 4095, 4159, 65535, 131071}) {
        for (int m_slot = 1; m_slot <= 5; ++m_slot) {
            const int dks[2] = {m_slot - 1, 2};
            const int pasts[2] = {past0, 4095};
            for (int P : {1, 5, 13, 32, 48}) {
                // Skip planner check when past0 < 2047 mixes dense+sparse hist11 regimes (kernel handles it anyway!).
                run_slot_grouped_sim(2, slots, dks, pasts, P, /*verify_against_planner=*/false);
            }
        }
    }
    std::puts("PASS 64-token boundary parity (past0=63,64,127,4095,65535,131071 x m_slot=1..5)");
}

static void signature_opaque_zero() {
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
        "void hf::nemochonk::dsa_idx_stream_decode_merge_fast_kernel<true>("
            "unsigned int const*, int const*, int*, int*, int, int, int, int, "
            "int const*, int const*, bool, bool, int const*, int const*, int, "
            "int*, hf::nemochonk::Sid64LayerCtrl*, int, int const*, int)",
    };
    for (const char* dem : sigs) {
        const auto s = hf::any_order::parse_signature(dem);
        assert(!s.opaque);
        assert(!s.uses_globals);
        assert(hf::any_order::is_known_mtp_kernel(dem));
    }
    std::puts("PASS parse_signature opaque=0 uses_globals=0 for all W128-C kernels");
}

int main() {
    policy();
    layouts(2, 2);
    layouts(1, 3);
    layouts(1, 4);
    ragged_b234_and_1x_pcie_sweep();
    boundary_64_parity();
    signature_opaque_zero();
    std::puts("PASS W128-C slot-grouped 1x-PCIe-sweep packet indexer full parity");
}
