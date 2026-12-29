// Wave-78 Track 3A CPU-only ASan/UBSan unit & adversarial stress test (0% GPU, no HIP).
//
// Compiles the REAL engine policy block verbatim from include/nemochonk_engine.hpp between
// [W78_T3A_POLICY_BEGIN] and [W78_T3A_POLICY_END].
//
// Build & run:
//   cd /home/hornung/AI/MegaSlot/nefon
//   sed -n '/\[W78_T3A_POLICY_BEGIN\]/,/\[W78_T3A_POLICY_END\]/p' include/nemochonk_engine.hpp > /tmp/w78_t3a_policy_block.inc
//   g++ -std=gnu++20 -O2 -Wall -Wextra -fsanitize=address,undefined -I /tmp
//       tests/test_w78_engine_vram_idx_digmtp_cpu.cpp -o /tmp/test_w78_engine_vram_idx_digmtp_cpu
//   /tmp/test_w78_engine_vram_idx_digmtp_cpu

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w78_t3a {
#include "w78_t3a_policy_block.inc"
} // namespace w78_t3a
} // namespace nemochonk
} // namespace hf

namespace {

using namespace hf::nemochonk::w78_t3a;

long g_checks = 0;
long g_fails = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// ============================================================================
// Suite 1: Hot-VRAM IdxK Expansion (524K -> 2,097,152) & 100% Expert Reserve
// ============================================================================
void test_hot_vram_expansion_and_expert_reserve() {
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    constexpr size_t kGiB = 1024ULL * kMiB;

    // 1. Verify BOTH EXL3 expert tensor naming layouts parse to 14,336 trunk + 512 MTP = 14,848 experts.
    std::unordered_map<std::string, size_t> expert_bytes;
    std::string key;
    // 28 trunk MoE layers x 512 experts = 14,336 experts (avg ~1.355 MiB each -> ~19,430 MiB)
    constexpr size_t kTrunkW1 = 710656; // 256-aligned
    constexpr size_t kTrunkW2 = 710656;
    for (int l = 0; l < 28; ++l) {
        for (int e = 0; e < 512; ++e) {
            const std::string t1 = "layers." + std::to_string(l) + ".feed_forward.experts." +
                                   std::to_string(e) + ".w1.trellis";
            const std::string t2 = "layers." + std::to_string(l) + ".feed_forward.experts." +
                                   std::to_string(e) + ".w2.trellis";
            check(extract_exl3_expert_key(t1, /*include_mtp=*/true, key), "trunk w1 key parsed");
            expert_bytes[key] += kTrunkW1;
            check(extract_exl3_expert_key(t2, /*include_mtp=*/true, key), "trunk w2 key parsed");
            expert_bytes[key] += kTrunkW2;
        }
    }
    // 1 MTP MoE layer x 512 experts using w1_experts.<id> / w2_experts.<id> layout (~1.518 MiB each -> ~777.5 MiB)
    constexpr size_t kMtpW1 = 796160;
    constexpr size_t kMtpW2 = 796160;
    for (int e = 0; e < 512; ++e) {
        const std::string t1 = "model.mtp_layers.0.ffn.experts.w1_experts." + std::to_string(e) + ".trellis";
        const std::string t2 = "model.mtp_layers.0.ffn.experts.w2_experts." + std::to_string(e) + ".trellis";
        check(!extract_exl3_expert_key(t1, /*include_mtp=*/false, key), "mtp skipped when include_mtp=false");
        check(extract_exl3_expert_key(t1, /*include_mtp=*/true, key), "mtp w1_experts key parsed");
        const std::string k1 = key;
        expert_bytes[k1] += kMtpW1;
        check(extract_exl3_expert_key(t2, /*include_mtp=*/true, key), "mtp w2_experts key parsed");
        check(key == k1, "mtp w1_experts and w2_experts collapse to identical expert key");
        expert_bytes[key] += kMtpW2;
    }
    // Non-expert tensors must return false.
    check(!extract_exl3_expert_key("layers.0.attention.wq.trellis", true, key), "non-expert rejected");
    check(!extract_exl3_expert_key("layers.0.feed_forward.experts.shared.w1.trellis", true, key), "non-numeric id rejected");

    check(expert_bytes.size() == 14848u, "exact 14,848 experts (14,336 trunk + 512 MTP) counted");

    std::vector<size_t> sizes;
    sizes.reserve(expert_bytes.size());
    for (const auto& kv : expert_bytes) sizes.push_back(kv.second);
    constexpr size_t kDevStruct = 64u;
    const size_t reserve = compute_expert_reserve_bytes(sizes, kDevStruct, 4ULL * kMiB);
    const size_t expected_raw = 14336ULL * (kTrunkW1 + kTrunkW2) + 512ULL * (kMtpW1 + kMtpW2);
    check(reserve == expected_raw + 14848ULL * kDevStruct + 4ULL * kMiB,
          "100.0% of all 14,848 trunk+MTP experts reserved with 0% tail trim");

    // 2. Verify arm_hot_vram_tier_tokens across 22,950 MiB -> 24,560 MiB arenas (100% experts preserved!).
    constexpr int kMaxSeq = 8388608;
    constexpr size_t kStep5 = 560ULL * kMiB;
    constexpr size_t kIdxRow = 72u;
    constexpr size_t kKvRow = 256u;
    constexpr int kLayers = 8;
    constexpr size_t kPinnedAlready = 1024ULL * kMiB;
    constexpr size_t kPinnedCap = 8ULL * kGiB;

    // Baseline arena_free_now ~ 20,928 MiB -> headroom after 100% experts + 560 MiB step5.
    const size_t arena_22950_free = reserve + kStep5 + 160ULL * kMiB; // 160 MiB free for IdxK
    // 163,840 tok = 90 MiB -> fits easily with 70 MiB headroom left.
    const int armed_164k = arm_hot_vram_tier_tokens(
        kMaxSeq, 163840, arena_22950_free, reserve, kStep5, kIdxRow, kKvRow, kLayers, kLayers,
        kPinnedAlready, kPinnedCap, false);
    check(armed_164k == 163840, "req=163840 arms exact 163840");
    // Requesting 524,288 (288 MiB) on 22,950 MiB MUST cap to <=160 MiB (0 evicted experts!).
    const int capped_524k = arm_hot_vram_tier_tokens(
        kMaxSeq, 524288, arena_22950_free, reserve, kStep5, kIdxRow, kKvRow, kLayers, kLayers,
        kPinnedAlready, kPinnedCap, false);
    check(capped_524k > 163840 && capped_524k < 524288 && (capped_524k % 256) == 0,
          "req=524288 on tight arena caps cleanly to 256-aligned fit");
    check(static_cast<size_t>(capped_524k) * kIdxRow * kLayers + reserve + kStep5 <= arena_22950_free,
          "capped hot tier NEVER encroaches on 100% expert_reserve + step5");

    // Arena with 288 MiB headroom -> exact 524,288 tok.
    const size_t arena_524k_free = reserve + kStep5 + 288ULL * kMiB;
    const int armed_524k = arm_hot_vram_tier_tokens(
        kMaxSeq, 524288, arena_524k_free, reserve, kStep5, kIdxRow, kKvRow, kLayers, kLayers,
        kPinnedAlready, kPinnedCap, false);
    check(armed_524k == 524288, "req=524288 arms exact 524288 when headroom=288 MiB");

    // Arena with 800 MiB headroom -> ~1.45M tokens (previously hard-clamped at 524,288!).
    const size_t arena_14m_free = reserve + kStep5 + 800ULL * kMiB;
    const int armed_14m = arm_hot_vram_tier_tokens(
        kMaxSeq, 2097152, arena_14m_free, reserve, kStep5, kIdxRow, kKvRow, kLayers, kLayers,
        kPinnedAlready, kPinnedCap, false);
    check(armed_14m > 1400000 && armed_14m <= 1500000 && (armed_14m % 256) == 0,
          "clamp lift unlocks ~1.45M VRAM IdxK tokens with 800 MiB headroom");
    check(static_cast<size_t>(armed_14m) * kIdxRow * kLayers + reserve + kStep5 <= arena_14m_free,
          "1.45M hot tier keeps 100% experts + step5 intact");

    // Arena with 2 GiB headroom -> hits exact upper clamp 2,097,152 (1,152 MiB IdxK, 4,096 MiB pinned KV).
    const size_t arena_2m_free = reserve + kStep5 + 2048ULL * kMiB;
    const int armed_2m = arm_hot_vram_tier_tokens(
        kMaxSeq, 4194304, arena_2m_free, reserve, kStep5, kIdxRow, kKvRow, kLayers, kLayers,
        kPinnedAlready, kPinnedCap, false);
    check(armed_2m == 2097152, "req=4M clamps cleanly at exact 2,097,152 upper limit");

    // Edge cases: batch_slab=true, max_seq<=1M, insufficient headroom -> 0.
    check(arm_hot_vram_tier_tokens(kMaxSeq, 524288, arena_2m_free, reserve, kStep5, kIdxRow, kKvRow,
                                   kLayers, kLayers, kPinnedAlready, kPinnedCap, true) == 0,
          "batch_slab_mode disables hot tier");
    check(arm_hot_vram_tier_tokens(1048576, 524288, arena_2m_free, reserve, kStep5, kIdxRow, kKvRow,
                                   kLayers, kLayers, kPinnedAlready, kPinnedCap, false) == 0,
          "max_seq<=1M disables hot tier");
    check(arm_hot_vram_tier_tokens(kMaxSeq, 524288, reserve + kStep5 + 10ULL * kMiB, reserve, kStep5,
                                   kIdxRow, kKvRow, kLayers, kLayers, kPinnedAlready, kPinnedCap, false) == 0,
          "headroom < 65,536 tok returns 0 (never evicts experts)");

    // next_smaller_hot_rung descends strictly monotonically to 0.
    int cur = 2097152;
    int steps = 0;
    while (cur > 0) {
        const int nxt = next_smaller_hot_rung(cur);
        check(nxt < cur, "next_smaller_hot_rung strictly decreases");
        cur = nxt;
        ++steps;
        check(steps <= 16, "next_smaller_hot_rung terminates");
    }
    check(steps == 10, "expected 10 rungs from 2,097,152 down to 0");

    // d_vram_idx_slab_ double-waste avoidance (>=524,288 auto-disables default 72 MiB; explicit env wins).
    check(resolve_vram_idx_slab_mib(163840, nullptr, nullptr) == 72, "hot=164K keeps default 72 MiB slab");
    check(resolve_vram_idx_slab_mib(524288, nullptr, nullptr) == 0, "hot=524K auto-skips redundant 72 MiB slab");
    check(resolve_vram_idx_slab_mib(1430272, nullptr, nullptr) == 0, "hot=1.43M auto-skips redundant 72 MiB slab");
    check(resolve_vram_idx_slab_mib(1430272, "72", nullptr) == 72, "explicit NEFON_IDX_VRAM_SLAB_MIB=72 overrides");
    check(resolve_vram_idx_slab_mib(163840, "0", nullptr) == 0, "explicit NEFON_IDX_VRAM_SLAB_MIB=0 overrides");
}

// ============================================================================
// Suite 2: DIG-MTP v2 (256 Sink + 8K/16K Sliding-Ring + 8-Slot Guard Band)
// ============================================================================

// Exact CPU mirror of nemochonk_remap_mtp_dig_topk_kernel so we verify the kernel's exact math!
void sim_remap_mtp_dig_topk(
    int base, std::vector<int32_t>& topk_idx, int32_t& topk_count,
    int cap, int topk_cap, bool kv_is_ring, int sink_slots, int guard_slots)
{
    if (cap <= 0 || topk_cap <= 0 || base < 0) return;
    const int s = (sink_slots > 0 && sink_slots < cap) ? sink_slots : 0;
    const int ring = cap - s;
    const int eff_guard = (kv_is_ring && guard_slots > 0 && guard_slots < ring) ? guard_slots : 0;
    if (base < cap - eff_guard) return;
    if (cap <= topk_cap) {
        const int valid_ring = ring - eff_guard;
        const int total_valid = s + valid_ring;
        const int out_n = (total_valid < topk_cap) ? total_valid : topk_cap;
        const int base_u = (base >= s) ? ((base - s) % ring) : 0;
        for (int i = 0; i < out_n; ++i) {
            if (i < s) {
                topk_idx[static_cast<size_t>(i)] = i;
            } else {
                const int ri = i - s;
                if (kv_is_ring) {
                    int u = base_u - ri;
                    if (u < 0) u += ring;
                    topk_idx[static_cast<size_t>(i)] = s + u;
                } else {
                    const int mapped = base - ri;
                    topk_idx[static_cast<size_t>(i)] = (mapped >= s) ? mapped : -1;
                }
            }
        }
        topk_count = out_n;
        return;
    }
    const int n = std::clamp(topk_count, 0, topk_cap);
    const int base_u = (base >= s) ? ((base - s) % ring) : 0;
    for (int i = 0; i < n; ++i) {
        const int slot = topk_idx[static_cast<size_t>(i)];
        if (slot < 0 || slot >= cap || slot > base) {
            topk_idx[static_cast<size_t>(i)] = -1;
        } else if (slot < s) {
            topk_idx[static_cast<size_t>(i)] = slot;
        } else {
            const int u = slot - s;
            int fwd = u - base_u;
            if (fwd < 0) fwd += ring;
            if (eff_guard > 0 && fwd >= 1 && fwd <= eff_guard) {
                topk_idx[static_cast<size_t>(i)] = -1;
            } else if (kv_is_ring) {
                topk_idx[static_cast<size_t>(i)] = slot;
            } else {
                int diff = base_u - u;
                if (diff < 0) diff += ring;
                const int mapped = base - diff;
                topk_idx[static_cast<size_t>(i)] = (mapped >= s && mapped <= base) ? mapped : -1;
            }
        }
    }
}

void test_dig_mtp_v2_policy_and_poison_guard() {
    // 1. Env resolution & outside-arena policy.
    check(resolve_dig_mtp_sink(2048, true, false, nullptr) == 0, "W=2048 default sink=0");
    check(resolve_dig_mtp_sink(4096, true, false, nullptr) == 256, "W=4096 default sink=256");
    check(resolve_dig_mtp_sink(8192, true, false, nullptr) == 256, "W=8192 default sink=256");
    check(resolve_dig_mtp_sink(16384, true, false, nullptr) == 256, "W=16384 default sink=256");
    check(resolve_dig_mtp_sink(16384, true, false, "0") == 0, "explicit sink=0 honored");
    check(resolve_dig_mtp_sink(2048, true, false, "64") == 64, "W=2048 explicit sink=64 honored");
    check(resolve_dig_mtp_sink(16384, true, true, nullptr) == 0, "batch_slab forces sink=0");
    check(resolve_dig_mtp_sink(4096, true, false, "99999") == 2048, "sink clamped to W/2");

    check(!dig_mtp_use_outside_arena(2048, true, true, false), "W=2048 stays in arena (backward compat)");
    check(dig_mtp_use_outside_arena(4096, true, true, false), "W=4096 uses outside-arena cudaMalloc");
    check(dig_mtp_use_outside_arena(8192, true, true, false), "W=8192 uses outside-arena cudaMalloc (2.56 MiB)");
    check(dig_mtp_use_outside_arena(16384, true, true, false), "W=16384 uses outside-arena cudaMalloc (5.125 MiB)");
    check(!dig_mtp_use_outside_arena(8192, true, true, true), "batch_slab stays in arena");

    // 2. Sink immutability even at pos = 335,255 and pos = 8,000,000!
    for (int W : {4096, 8192, 16384}) {
        const int S = 256;
        for (int p = 0; p < S; ++p) {
            check(dig_mtp_phys_slot(p, W, S) == p, "sink pos < S maps to identity slot");
        }
        for (int p : {S, S + 1, W - 1, W, W + 1, 335255, 1048576, 8000000}) {
            const int sl = dig_mtp_phys_slot(p, W, S);
            check(sl >= S && sl < W, "pos >= S NEVER overwrites pinned sink [0..S-1]");
        }
    }

    // 3. Adversarial Bug M1 Future-Slot Poisoning Proof across W in {2048, 4096, 8192, 16384},
    //    n_acc in {0, 1, 2, 3}, M in {4, 7, 8}, wrap boundaries + 335,255 + 8,000,000!
    constexpr int kTopK = 2048;
    struct Cfg { int W; int S; };
    const Cfg cfgs[] = {{2048, 0}, {2048, 64}, {4096, 256}, {8192, 256}, {16384, 256}};
    long poison_checks = 0;
    for (const Cfg c : cfgs) {
        const int W = c.W;
        const int S = c.S;
        const int G = dig_mtp_eff_guard(W, S, /*kv_is_ring=*/true);
        check(G == kDigMtpGuardSlots, "guard band is 8 slots");
        const int mqa_topk = dig_mtp_mqa_topk(W, kTopK, S, /*dig_active=*/true, /*kv_is_ring=*/true);

        const int test_bases[] = {
            0, 1, S > 0 ? S - 1 : 0, S, 1024, 2039, 2040, 2046, 2047, 2048,
            W - 10, W - 8, W - 4, W - 2, W - 1, W, W + 1, W + 7,
            335253, 335254, 335255, 1048575, 7999995, 8000000};

        for (int P : test_bases) {
            if (P < 0) continue;
            for (int M : {4, 7, 8}) {
                for (int n_acc = 0; n_acc < std::min(M, 4); ++n_acc) {
                    // Simulate committed state up to P - 1, then verify_whole speculatively writes P..P+M-1.
                    std::vector<int> slot_pos(static_cast<size_t>(W), -1);
                    std::vector<bool> slot_poisoned(static_cast<size_t>(W), false);
                    // Populate sink if P >= S.
                    for (int s = 0; s < std::min(S, P); ++s) slot_pos[static_cast<size_t>(s)] = s;
                    // Populate committed ring history ending at P - 1.
                    const int ring_start = std::max(S, P - (W - S));
                    for (int p = ring_start; p < P; ++p) {
                        slot_pos[static_cast<size_t>(dig_mtp_phys_slot(p, W, S))] = p;
                    }
                    // Verify speculatively writes P .. P + M - 1.
                    const int base = P + 1 + n_acc; // cursor after mtp_advance_cursor(1 + n_acc)
                    for (int m = 0; m < M; ++m) {
                        const int lp = P + m;
                        const int sl = dig_mtp_phys_slot(lp, W, S);
                        slot_pos[static_cast<size_t>(sl)] = lp;
                        // Positions >= base are UNCOMMITTED/REJECTED!
                        if (lp >= base) slot_poisoned[static_cast<size_t>(sl)] = true;
                    }

                    // Now draft_mtp runs d = 0, 1, 2 starting at `base`.
                    for (int d = 0; d < 3; ++d) {
                        const int cur_base = base + d;
                        const int w_slot = dig_mtp_phys_slot(cur_base, W, S);
                        slot_pos[static_cast<size_t>(w_slot)] = cur_base;
                        slot_poisoned[static_cast<size_t>(w_slot)] = false; // overwritten by current draft!

                        const int score_pos = std::min(cur_base, W - 1);
                        const int mqa_seq_len = score_pos + 1;
                        const bool mqa_use_sparse = (mqa_seq_len > mqa_topk);

                        if (!mqa_use_sparse) {
                            // MQA attends densely to [0 .. mqa_seq_len - 1] — NONE may be poisoned!
                            for (int sl = 0; sl < mqa_seq_len; ++sl) {
                                check(!slot_poisoned[static_cast<size_t>(sl)],
                                      "dense MQA never attends to a rejected future slot");
                                check(slot_pos[static_cast<size_t>(sl)] <= cur_base,
                                      "dense MQA slot logical_pos <= cur_base");
                                ++poison_checks;
                            }
                        } else {
                            // Build adversarial topk_idx that DELIBERATELY prioritizes EVERY poisoned
                            // future slot + sink slots + recent slots so any guard hole fails immediately!
                            std::vector<int32_t> topk_idx(static_cast<size_t>(kTopK), -1);
                            int32_t topk_cnt = 0;
                            if (W > kTopK) {
                                // Adversarial scorer puts ALL poisoned slots FIRST into top-2048!
                                for (int sl = 0; sl <= score_pos && topk_cnt < kTopK; ++sl) {
                                    if (slot_poisoned[static_cast<size_t>(sl)]) {
                                        topk_idx[static_cast<size_t>(topk_cnt++)] = sl;
                                    }
                                }
                                // Fill remaining with sink + recent slots.
                                for (int sl = 0; sl < std::min(S, score_pos + 1) && topk_cnt < kTopK; ++sl) {
                                    if (!slot_poisoned[static_cast<size_t>(sl)]) {
                                        topk_idx[static_cast<size_t>(topk_cnt++)] = sl;
                                    }
                                }
                                for (int back = 0; back < W && topk_cnt < kTopK; ++back) {
                                    const int lp = cur_base - back;
                                    if (lp < S) break;
                                    const int sl = dig_mtp_phys_slot(lp, W, S);
                                    if (sl <= score_pos && !slot_poisoned[static_cast<size_t>(sl)]) {
                                        topk_idx[static_cast<size_t>(topk_cnt++)] = sl;
                                    }
                                }
                            } else {
                                // W <= kTopK: scorer_sparse=false, remap overwrites topk_idx completely.
                                topk_cnt = mqa_seq_len;
                            }

                            sim_remap_mtp_dig_topk(
                                cur_base, topk_idx, topk_cnt, W, kTopK, /*kv_is_ring=*/true, S, G);

                            const int n_sel = std::min(topk_cnt, mqa_topk);
                            std::unordered_set<int> seen;
                            int sink_attended = 0;
                            for (int i = 0; i < n_sel; ++i) {
                                const int sl = topk_idx[static_cast<size_t>(i)];
                                if (sl < 0 || sl >= mqa_seq_len) continue; // MQA skips invalid/-1
                                check(!slot_poisoned[static_cast<size_t>(sl)],
                                      "sparse MQA NEVER attends to rejected future slot (Bug M1 fixed!)");
                                check(slot_pos[static_cast<size_t>(sl)] <= cur_base,
                                      "attended slot logical_pos <= cur_base");
                                check(dig_mtp_slot_is_valid(sl, cur_base, W, S, G),
                                      "attended slot satisfies dig_mtp_slot_is_valid()");
                                if (W <= kTopK) {
                                    check(seen.insert(sl).second, "W<=topk emitted slots have zero duplicates");
                                }
                                if (sl < S) {
                                    check(slot_pos[static_cast<size_t>(sl)] == sl,
                                          "pinned sink slot retains original logical_pos == sl");
                                    ++sink_attended;
                                }
                                ++poison_checks;
                            }
                            if (S > 0 && cur_base >= S) {
                                check(sink_attended == S, "all S pinned sink slots remain preserved & attendable");
                            }
                        }
                    }
                }
            }
        }
    }
    check(poison_checks > 100000, "executed >100k adversarial future-slot checks");

    // 4. Verify dig_mtp_batch_write_slices matches elementwise dig_mtp_phys_slot across all boundaries.
    for (int W : {2048, 8192, 16384}) {
        const int S = (W > 2048) ? 256 : 0;
        const int starts[] = {0, 100, 250, 255, 256, W - 10, W - 1, W, 335250, 7999990};
        const int counts[] = {1, 4, 16, 256, 1024, 2048, 20000};
        for (int kv_pos : starts) {
            for (int B : counts) {
                std::vector<int> ref(static_cast<size_t>(W), -1);
                for (int i = 0; i < B; ++i) {
                    ref[static_cast<size_t>(dig_mtp_phys_slot(kv_pos + i, W, S))] = kv_pos + i;
                }
                std::vector<int> got(static_cast<size_t>(W), -1);
                DigMtpBatchSlice sl[3];
                const int n_sl = dig_mtp_batch_write_slices(kv_pos, B, W, S, sl);
                check(n_sl >= 1 && n_sl <= 3, "batch write splits into 1..3 contiguous slices");
                for (int k = 0; k < n_sl; ++k) {
                    check(sl[k].dst_slot >= 0 && sl[k].dst_slot + sl[k].len <= W, "slice bounds in [0, W)");
                    for (int j = 0; j < sl[k].len; ++j) {
                        got[static_cast<size_t>(sl[k].dst_slot + j)] = kv_pos + sl[k].src_off + j;
                    }
                }
                check(got == ref, "batch_write_slices matches elementwise Sink+Ring mapping bit-for-bit");
            }
        }
    }

    // 5. Verify dig_mtp_prefill_skip_window + chunked prefill populates exact sink [0..S-1] + tail!
    for (int W : {2048, 8192, 16384}) {
        const int S = (W > 2048) ? 256 : 0;
        for (int end : {1024, 10000, 20000, 335255}) {
            // Ground truth: populate ALL rows 0..end-2 without skipping.
            std::vector<int> full_ring(static_cast<size_t>(W), -1);
            for (int p = 0; p < end - 1; ++p) {
                full_ring[static_cast<size_t>(dig_mtp_phys_slot(p, W, S))] = p;
            }
            int sink_end = 0, tail_start = 0;
            const bool apply = dig_mtp_prefill_skip_window(end, W, S, sink_end, tail_start);
            if (end == 335255 && W == 16384) {
                check(apply && sink_end == 256 && tail_start == 335254 - (16384 - 256),
                      "335,255 @ W=16K, S=256 skips [256, 319126) (>95% skipped)");
            }
            for (int chunk : {1, 17, 256, 2048, 4096}) {
                std::vector<int> fast_ring(static_cast<size_t>(W), -1);
                int populated = 0;
                for (int p_log = 0; p_log < end - 1; p_log += chunk) {
                    const int count = std::min(chunk, (end - 1) - p_log);
                    if (!apply || tail_start <= sink_end) {
                        for (int j = 0; j < count; ++j) {
                            fast_ring[static_cast<size_t>(dig_mtp_phys_slot(p_log + j, W, S))] = p_log + j;
                            ++populated;
                        }
                        continue;
                    }
                    int sink_n = 0;
                    if (sink_end > 0 && p_log < sink_end) {
                        sink_n = std::min(count, sink_end - p_log);
                        for (int j = 0; j < sink_n; ++j) {
                            fast_ring[static_cast<size_t>(dig_mtp_phys_slot(p_log + j, W, S))] = p_log + j;
                            ++populated;
                        }
                    }
                    const int mid_end = std::clamp(tail_start - p_log, sink_n, count);
                    for (int j = mid_end; j < count; ++j) {
                        fast_ring[static_cast<size_t>(dig_mtp_phys_slot(p_log + j, W, S))] = p_log + j;
                        ++populated;
                    }
                }
                check(fast_ring == full_ring,
                      "prefill skip window produces bit-identical final Sink+Ring state");
                if (end == 335255) {
                    check(populated == W, "335,255 prefill populates EXACTLY W rows (S sink + W-S tail)");
                }
            }
        }
    }
}

// ============================================================================
// Suite 3: Bug B1 Zero-Churn Hot-Tier State Machine
// ============================================================================
void test_hot_tier_zero_churn_state_machine() {
    HotTierZeroChurnState st{};
    st.init(163840);
    check(st.active && !st.spilled && !st.rearm_pending, "starts hot");

    // Pre-spill short turns: reset_sequence stays hot with 0 graph wipes, 0 spills.
    for (int t = 0; t < 10; ++t) {
        st.on_reset_sequence();
        check(st.on_restore_prefix(4096, 8192, 4096) == 0, "pre-spill restore stays hot");
    }
    check(st.spill_calls == 0 && st.graph_wipes == 0, "0 spills & 0 wipes pre-spill");

    // Long prompt crosses 163,840 -> single real spill with valid_rows = 163,840.
    check(st.on_spill(163840), "initial spill at 163,840");
    check(!st.active && st.spilled && st.spill_calls == 1 && st.zero_row_spills == 0 && st.graph_wipes == 1,
          "1 real spill, 1 graph wipe, 0 zero-row spills");

    // Replay the exact :4481 44-turn post-spill browser trace (335,255 tokens)!
    for (int turn = 0; turn < 44; ++turn) {
        st.on_reset_sequence();
        check(!st.active && st.spilled && st.rearm_pending, "reset_sequence defers hot re-arm");
        const int rc = st.on_restore_prefix(335104, 335254, 0);
        check(rc == 0, "335K restore stays pageable without re-spilling");
        check(!st.active && st.spilled && !st.rearm_pending, "rearm_pending cleared after 335K restore");
    }
    check(st.spill_calls == 1, "44 post-spill turns caused ZERO extra spills");
    check(st.zero_row_spills == 0, "ZERO W49A rows=0 spills (was 44x!)");
    check(st.graph_wipes == 1, "ZERO post-spill graph wipes across all 44 turns (was 88x!)");

    // Partial prefix hit on a 335K prompt (restored=65,536 <= hot, but max_restore=335,254 > hot):
    // MUST stay pageable so we don't bounce hot->pageable immediately!
    st.on_reset_sequence();
    check(st.on_restore_prefix(65536, 335254, 0) == 0, "partial prefix hit on >hot prompt stays pageable");
    check(!st.active && st.spilled && st.graph_wipes == 1 && st.zero_row_spills == 0,
          "partial hit causes 0 graph wipes & 0 rows=0 spills");

    // Prefix miss on a fresh 335K prompt: stays pageable (0 churn!).
    st.on_reset_sequence();
    check(st.on_begin_sequence(335255) == 0, "fresh 335K prompt after spill stays pageable");
    check(!st.active && st.spilled && st.graph_wipes == 1, "0 extra graph wipes on fresh 335K");

    // Switch back to a genuinely short 4K prompt (restore hit): cleanly re-arms Hot-VRAM!
    st.on_reset_sequence();
    check(st.on_restore_prefix(4096, 4300, 0) == -1, "genuine short turn re-arms Hot-VRAM");
    check(st.active && !st.spilled && !st.rearm_pending && st.graph_wipes == 2,
          "clean single re-arm transition when switching to short prompt");

    // Spill again, then fresh short prompt (prefix miss -> eval_prefill target=2048): cleanly re-arms!
    check(st.on_spill(163840), "second real spill");
    st.on_reset_sequence();
    check(st.on_begin_sequence(2048) == -1, "fresh short prompt after spill re-arms Hot-VRAM");
    check(st.active && !st.spilled && !st.rearm_pending && st.zero_row_spills == 0,
          "re-armed cleanly with 0 zero-row spills");
}

// ============================================================================
// Suite 4: Native-8M Decode / V4 / mFlashKV Pure Policy Gates
// ============================================================================
void test_native_8m_policy_gates() {
    // Bug V1: want_cpu_avx512_m1 MUST be false under idx_native_pool_active OR null linear host ptr.
    check(!want_cpu_avx512_m1_eligible(1, true, true, true, /*idx_native=*/true, /*has_lin=*/false,
                                       true, 335255, 2049, 8),
          "Bug V1 fixed: want_cpu_avx512_m1=false post-spill under native idx pin (restores m1_whole_graph)");
    check(!want_cpu_avx512_m1_eligible(1, true, true, true, /*idx_native=*/true, /*has_lin=*/true,
                                       true, 335255, 2049, 8),
          "idx_native_pool_active alone blocks want_cpu_avx512_m1");
    check(!want_cpu_avx512_m1_eligible(1, true, true, true, /*idx_native=*/false, /*has_lin=*/false,
                                       true, 335255, 2049, 8),
          "null h_dsa_idx_k_cache_ blocks want_cpu_avx512_m1");
    check(want_cpu_avx512_m1_eligible(1, true, true, true, /*idx_native=*/false, /*has_lin=*/true,
                                      true, 335255, 2049, 8),
          "legacy non-8M linear host idx still enables want_cpu_avx512_m1");

    // Bug R3: mFlashKV bypass under native pin.
    check(mflashkv_bypass_under_native_pin(true, true, false, false),
          "Bug R3 fixed: mFlashKV bypassed when both native pools active");
    check(!mflashkv_bypass_under_native_pin(true, false, false, false),
          "mFlashKV kept if idx pool unpinned");
    check(!mflashkv_bypass_under_native_pin(true, true, true, false),
          "mFlashKV kept in batch_slab_mode");
    check(!mflashkv_bypass_under_native_pin(true, true, false, true),
          "mFlashKV kept if explicit CPU MQA requested");

    // Bug R4: post-spill v4_step_early_stop_ enabled under native 8M.
    check(v4_early_stop_tier_eligible(false, false, false), "pre-spill V4 early-stop enabled");
    check(v4_early_stop_tier_eligible(true, true, true), "Bug R4 fixed: post-spill native 8M V4 early-stop enabled");
    check(!v4_early_stop_tier_eligible(true, true, false), "post-spill unpinned V4 early-stop stays off");

    // Breakthrough #3: M=1 V4 EU staging eligibility.
    constexpr size_t kSlabBytes = 4784128u; // ~4.56 MiB
    check(m1_v4_eu_stash_eligible(1, true, true, true, true, true, true, kSlabBytes, 2048, 256),
          "M=1 V4 EU stash eligible for K=2048, 256B K4V2 in 4.56 MiB slab");
    check(!m1_v4_eu_stash_eligible(4, true, true, true, true, true, true, kSlabBytes, 2048, 256),
          "M=4 uses normal ExactUnion path, not M=1 stash");
    check(!m1_v4_eu_stash_eligible(1, false, true, true, true, true, true, kSlabBytes, 2048, 256),
          "V4 off disables M=1 V4 EU stash");
    check(!m1_v4_eu_stash_eligible(1, true, true, true, true, true, true, 256u * 1024u, 2048, 256),
          "undersized EU staging buffer safely rejects M=1 stash");
}

} // namespace

int main() {
    test_hot_vram_expansion_and_expert_reserve();
    test_dig_mtp_v2_policy_and_poison_guard();
    test_hot_tier_zero_churn_state_machine();
    test_native_8m_policy_gates();
    std::printf("[test_w78_engine_vram_idx_digmtp_cpu] checks=%ld fails=%ld -> %s\n",
                g_checks, g_fails, (g_fails == 0) ? "PASS" : "FAIL");
    return (g_fails == 0) ? 0 : 1;
}
