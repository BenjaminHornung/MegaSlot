// Wave-144-E CPU-only verification suite (0% GPU, zero :4481/:4482 contact).
// Covers:
//   - Pillar 1 (INV-H30B): 7950X3D CCD0 96 MiB V-Cache EPOCH_TAGGED_RCU shared repo
//     suffix-trie (budget hard-kills, exact 16 B slot, 2,000+ step stale rejection,
//     100% poison graceful fallback with TVD=0, and 4-reader + 1-writer concurrent RCU).
//   - Pillar 2 (INV-H30C): Smooth NoPE-DSA n_ret(L), W_loc(L) exact 64 B control struct,
//     CRC-32 integrity, exact floor_64 anchors (346.4 & 451.0 MiB K4V2/K2V2),
//     Delta_hyst=2048 chatter reduction >= 75%, PIN_RESCUE_FOLD vs BLIND_FOLD + NaN guard.
//   - Settings registry checks: both default-"0" Bool flags present, 0 duplicate names.

#include "nemochonk_w144_e_rcu_vcache_trie_and_dyn_nret.hpp"
#include "settings_registry.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace w144e = hf::nemochonk::w144e;

static int g_checks = 0;

static void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::abort();
    }
}

// -----------------------------------------------------------------------------
// Pillar 1: Budget hard-kill guards & exact audited physics numbers
// -----------------------------------------------------------------------------
static void test_rcu_budget_guards() {
    // Shared W143-A base = 9.03 MiB, DELTA_10% @ 48 MiB => ws=79.03, peak=83.83, margin=+12.17
    {
        w144e::VcacheRcuBudgetRequest req;
        req.requested_cap_mib = 48.0;
        req.w143a_base_mib = 9.03;
        req.w143a_per_slot = false;
        req.mode = w144e::RcuUpdateMode::Delta10Pct;
        const auto d = w144e::plan_vcache_rcu_budget(req);
        check(d.ok, "48 MiB DELTA_10% shared base must pass");
        check(!d.auto_clamped, "48 MiB shared base must not auto-clamp");
        check(std::abs(d.effective_cap_mib - 48.0) < 1e-6, "effective_cap == 48 MiB");
        check(std::abs(d.peak_ws_mib - 83.83) < 0.05, "peak_ws ~= 83.83 MiB");
        check(d.margin_mib > 12.0 && d.margin_mib < 12.3, "margin ~= +12.2 MiB");
    }

    // Per-slot W143-A (4 x 9.03 = 36.12 MiB) auto-clamps 48 -> 16 MiB (peak 75.72 <= 96 MiB)
    {
        w144e::VcacheRcuBudgetRequest req;
        req.requested_cap_mib = 48.0;
        req.w143a_base_mib = 9.03;
        req.w143a_per_slot = true;
        req.mode = w144e::RcuUpdateMode::Delta10Pct;
        const auto d = w144e::plan_vcache_rcu_budget(req);
        check(d.ok, "per-slot base with 48 MiB request auto-clamps to safe 16 MiB");
        check(d.auto_clamped, "auto_clamped flag must be set");
        check(std::abs(d.effective_cap_mib - 16.0) < 1e-6, "clamped cap == 16 MiB");
        check(std::abs(d.peak_ws_mib - 75.72) < 0.05, "peak_ws ~= 75.72 MiB");
        check(d.margin_mib > 20.0, "margin > 20 MiB");
    }

    // Hard-kill >= 64 MiB (64 MiB and 80 MiB)
    for (double bad_cap : {64.0, 80.0, 96.0}) {
        w144e::VcacheRcuBudgetRequest req;
        req.requested_cap_mib = bad_cap;
        req.w143a_base_mib = 9.03;
        req.mode = w144e::RcuUpdateMode::Delta10Pct;
        const auto d = w144e::plan_vcache_rcu_budget(req);
        check(!d.ok, "cap >= 64 MiB must be hard-killed");
        check(d.status == w144e::RcuCapStatus::L3ThrashCapRejected,
              "status == L3ThrashCapRejected");
    }

    // Hard-kill FULL_COPY_2x >= 32 MiB (allow 16 MiB)
    {
        w144e::VcacheRcuBudgetRequest req16;
        req16.requested_cap_mib = 16.0;
        req16.mode = w144e::RcuUpdateMode::FullCopy2x;
        const auto d16 = w144e::plan_vcache_rcu_budget(req16);
        check(d16.ok, "16 MiB FULL_COPY_2x must pass (peak 63.03 MiB)");
        check(std::abs(d16.peak_ws_mib - 63.03) < 0.05, "16 MiB FULL_COPY peak ~= 63.03");

        for (double bad_fc : {32.0, 48.0}) {
            w144e::VcacheRcuBudgetRequest req;
            req.requested_cap_mib = bad_fc;
            req.mode = w144e::RcuUpdateMode::FullCopy2x;
            const auto d = w144e::plan_vcache_rcu_budget(req);
            check(!d.ok, "FULL_COPY_2x >= 32 MiB must be hard-killed");
            check(d.status == w144e::RcuCapStatus::FullCopyThrashRejected,
                  "status == FullCopyThrashRejected");
        }
    }

    // Non-finite / zero / negative inputs fail closed
    {
        w144e::VcacheRcuBudgetRequest req;
        req.requested_cap_mib = std::numeric_limits<double>::quiet_NaN();
        check(!w144e::plan_vcache_rcu_budget(req).ok, "NaN cap rejected");
        req.requested_cap_mib = 0.0;
        check(!w144e::plan_vcache_rcu_budget(req).ok, "0 cap rejected");
        req.requested_cap_mib = -16.0;
        check(!w144e::plan_vcache_rcu_budget(req).ok, "negative cap rejected");
    }

    // Init fails closed on rejected budget
    {
        w144e::RcuSharedRepoTrie trie;
        w144e::VcacheRcuBudgetRequest req;
        req.requested_cap_mib = 64.0;
        const auto d = trie.init(req);
        check(!d.ok && !trie.initialized(), "trie.init rejects 64 MiB fail-closed");
    }
}

// -----------------------------------------------------------------------------
// Pillar 1: 2,000+ step stale-edit rejection (0.00% stale emitted!)
// -----------------------------------------------------------------------------
static void test_rcu_staleness_2000_steps() {
    w144e::RcuSharedRepoTrie trie;
    w144e::VcacheRcuBudgetRequest req;
    req.requested_cap_mib = 48.0;
    req.mode = w144e::RcuUpdateMode::Delta10Pct;
    // Compact scaled slabs (<= 1.2 MiB RSS total!)
    const auto d = trie.init(req, 1u << 20 /* 1 MiB base */, 102400u /* <= 10% */);
    check(d.ok && trie.initialized(), "compact trie init ok");
    check(trie.delta_bytes() * 10u <= trie.base_bytes(), "delta slab strictly <= 10% of base");

    constexpr uint16_t kNumFiles = 64;
    constexpr int kKeysPerFile = 16;
    struct KeyState {
        uint64_t key_hash = 0;
        uint16_t file_id = 0;
        int32_t truth_token = 0;
        bool deleted = false;
    };
    std::vector<KeyState> keys;
    keys.reserve(kNumFiles * kKeysPerFile);

    for (uint16_t f = 0; f < kNumFiles; ++f) {
        for (int k = 0; k < kKeysPerFile; ++k) {
            int32_t ctx[4] = {static_cast<int32_t>(f), k, 7, 13};
            const uint64_t kh = w144e::hash_suffix_key(ctx, 4);
            const int32_t tok = static_cast<int32_t>(1000 + f * 32 + k);
            check(trie.seed_base(kh, tok, f), "seed_base succeeds within load factor");
            keys.push_back({kh, f, tok, false});
        }
    }

    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_u64 = [&]() {
        rng = w144e::splitmix64_mix(rng);
        return rng;
    };

    uint64_t stale_emitted = 0;
    uint64_t exact_hits = 0;
    uint64_t spec_tvd_mismatch = 0;
    constexpr int kSteps = 2500;

    for (int step = 0; step < kSteps; ++step) {
        // 4% file edit rate per step (matches N95-H30B audit)
        if ((next_u64() % 100ULL) < 4ULL) {
            const uint16_t f = static_cast<uint16_t>(next_u64() % kNumFiles);
            std::vector<w144e::RcuSharedRepoTrie::DeltaEdit> edits;
            // Half the keys get updated tokens in delta; half are deleted (must reject base!).
            for (int k = 0; k < kKeysPerFile; ++k) {
                auto& ks = keys[static_cast<size_t>(f) * kKeysPerFile + static_cast<size_t>(k)];
                if ((k % 2) == 0) {
                    ks.truth_token += 100;
                    ks.deleted = false;
                    edits.push_back({ks.key_hash, ks.truth_token, f});
                } else {
                    ks.deleted = true;
                }
            }
            (void)trie.apply_file_edit(f, edits.data(), edits.size());
        }

        // Probe a random key and verify 0.00% stale emitted!
        const size_t idx = static_cast<size_t>(next_u64() % keys.size());
        const KeyState& ks = keys[idx];
        const auto res = trie.lookup(ks.key_hash);
        if (res.hit) {
            if (ks.deleted || res.next_token != ks.truth_token) {
                ++stale_emitted;
            } else {
                ++exact_hits;
            }
        }
        const auto vr = w144e::verify_draft_token_tvd0(res.hit, res.next_token, ks.truth_token);
        if (vr.emitted_token != ks.truth_token) ++spec_tvd_mismatch;
    }

    const auto tel = trie.telemetry();
    check(stale_emitted == 0u, "0.00% stale emitted across 2,500 steps");
    check(spec_tvd_mismatch == 0u, "TVD=0 exact across 2,500 steps");
    check(exact_hits > 0u, "must observe valid non-stale hits");
    check(tel.stale_filtered > 0u, "stale_filtered telemetry must be > 0 after edits");
    check(tel.file_edits > 50u, "expected ~100 file edits at 4% over 2,500 steps");
    std::printf(
        "[w144e] INV-H30B 2500-step staleness: stale_emitted=0 exact_hits=%llu "
        "stale_filtered=%llu edits=%llu publishes=%llu\n",
        static_cast<unsigned long long>(exact_hits),
        static_cast<unsigned long long>(tel.stale_filtered),
        static_cast<unsigned long long>(tel.file_edits),
        static_cast<unsigned long long>(tel.delta_publishes));
}

// -----------------------------------------------------------------------------
// Pillar 1: Adversarial 100% poisoned table degrades gracefully (TVD=0)
// -----------------------------------------------------------------------------
static void test_rcu_adversarial_poison_tvd0() {
    w144e::RcuSharedRepoTrie trie;
    w144e::VcacheRcuBudgetRequest req;
    req.requested_cap_mib = 16.0;
    const auto d = trie.init(req, 65536u, 6144u);
    check(d.ok, "poison test init ok");

    constexpr int kKeys = 64;
    std::vector<uint64_t> khs;
    for (int i = 0; i < kKeys; ++i) {
        int32_t ctx[2] = {i, 999};
        const uint64_t kh = w144e::hash_suffix_key(ctx, 2);
        khs.push_back(kh);
        check(trie.seed_base(kh, 42 + i, 3u), "seed poison test key");
    }

    // Case A: poison with mismatched epoch (valid file_id) -> 100% filtered as stale.
    trie.poison_all_slots_for_test(-77777, 3u);
    for (int i = 0; i < kKeys; ++i) {
        const auto res = trie.lookup(khs[static_cast<size_t>(i)]);
        check(!res.hit && res.stale_filtered, "mismatched epoch poison must be filtered");
        const auto vr = w144e::verify_draft_token_tvd0(res.hit, res.next_token, 42 + i);
        check(vr.emitted_token == 42 + i && vr.fallback_used, "TVD=0 fallback on stale poison");
    }

    // Case B: poison with out-of-bounds file_id -> 100% filtered as poison (no OOB read!).
    trie.poison_all_slots_for_test(-88888, static_cast<uint16_t>(w144e::kMaxTrackedFiles + 5u));
    for (int i = 0; i < kKeys; ++i) {
        const auto res = trie.lookup(khs[static_cast<size_t>(i)]);
        check(!res.hit && res.poison_filtered, "OOB file_id poison must be filtered safely");
        const auto vr = w144e::verify_draft_token_tvd0(res.hit, res.next_token, 42 + i);
        check(vr.emitted_token == 42 + i && vr.fallback_used, "TVD=0 fallback on OOB poison");
    }

    // Case C: direct TVD=0 verification with 100% maximally poisoned draft tokens
    int32_t accepted = 0;
    for (int i = 0; i < 1000; ++i) {
        const int32_t target = 100 + (i % 50);
        const int32_t bad_draft = target + 12345;
        const auto vr = w144e::verify_draft_token_tvd0(true, bad_draft, target);
        check(vr.emitted_token == target && vr.fallback_used && !vr.accepted,
              "100% poisoned draft must yield TVD=0 target");
        if (vr.accepted) ++accepted;
    }
    check(accepted == 0, "0 accepted under 100% poisoned drafts");
}

// -----------------------------------------------------------------------------
// Pillar 1: 4-reader + 1-writer concurrent lock-free RCU stress test
// -----------------------------------------------------------------------------
static void test_rcu_multithread_4r_1w() {
    w144e::RcuSharedRepoTrie trie;
    w144e::VcacheRcuBudgetRequest req;
    req.requested_cap_mib = 48.0;
    const auto d = trie.init(req, 524288u /* 512 KiB */, 51200u /* <= 10% */);
    check(d.ok, "MT RCU init ok");

    constexpr size_t kNumKeys = 128;
    constexpr uint16_t kFileId = 7u;
    std::vector<uint64_t> khs(kNumKeys);
    for (size_t i = 0; i < kNumKeys; ++i) {
        int32_t ctx[2] = {static_cast<int32_t>(i), 31337};
        khs[i] = w144e::hash_suffix_key(ctx, 2);
        check(trie.seed_base(khs[i], static_cast<int32_t>(i), kFileId), "MT seed base");
    }

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> torn_reads{0};
    std::atomic<uint64_t> total_reads{0};
    std::atomic<uint64_t> total_hits{0};

    // Every valid token written has encoding: (gen << 16) | key_idx.
    // A torn read would mix gen from one slot write and key_idx from another (or wrong key).
    std::vector<std::thread> readers;
    for (size_t rid = 0; rid < 4; ++rid) {
        readers.emplace_back([&, rid]() {
            uint64_t local_reads = 0;
            uint64_t local_hits = 0;
            size_t idx = rid * 17u;
            while (!stop.load(std::memory_order_relaxed)) {
                idx = (idx + 1u) % kNumKeys;
                const auto res = trie.lookup_with_reader(rid, khs[idx]);
                ++local_reads;
                if (res.hit) {
                    ++local_hits;
                    const uint32_t val = static_cast<uint32_t>(res.next_token);
                    const bool base_encoding = (val == static_cast<uint32_t>(idx));
                    const bool delta_encoding = ((val & 0xFFFFu) == static_cast<uint32_t>(idx)) &&
                                                ((val >> 16) >= 1u);
                    if (!base_encoding && !delta_encoding) {
                        torn_reads.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                    if (res.file_id != kFileId || res.gen_epoch == w144e::kEmptyEpoch) {
                        torn_reads.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                }
            }
            total_reads.fetch_add(local_reads, std::memory_order_relaxed);
            total_hits.fetch_add(local_hits, std::memory_order_relaxed);
        });
    }

    // Single writer performs 400 RCU delta publishes with epoch bumps.
    std::vector<w144e::RcuSharedRepoTrie::DeltaEdit> batch(kNumKeys);
    for (uint32_t round = 1; round <= 400; ++round) {
        for (size_t i = 0; i < kNumKeys; ++i) {
            batch[i] = {khs[i], static_cast<int32_t>((round << 16) | static_cast<uint32_t>(i)),
                        kFileId};
        }
        (void)trie.apply_file_edit(kFileId, batch.data(), batch.size());
    }
    stop.store(true, std::memory_order_release);
    for (auto& t : readers) t.join();

    check(torn_reads.load() == 0u, "zero torn reads under 4R+1W concurrent RCU");
    check(total_reads.load() > 1000u, "readers executed substantial concurrent lookups");
    std::printf(
        "[w144e] INV-H30B MT 4R+1W: reads=%llu hits=%llu torn=%llu publishes=%llu\n",
        static_cast<unsigned long long>(total_reads.load()),
        static_cast<unsigned long long>(total_hits.load()),
        static_cast<unsigned long long>(torn_reads.load()),
        static_cast<unsigned long long>(trie.telemetry().delta_publishes));
}

// -----------------------------------------------------------------------------
// Pillar 2: Smooth NoPE-DSA n_ret(L), W_loc(L), 64 B struct, hysteresis & PIN_RESCUE
// -----------------------------------------------------------------------------
static void test_smooth_nope_dsa_boundaries_and_crc() {
    static_assert(sizeof(w144e::SmoothNopeDsaCtrl) == 64);
    static_assert(alignof(w144e::SmoothNopeDsaCtrl) == 64);

    // Exact floor_64 anchors matching N95-H30C / Neon #3 audit table
    check(w144e::compute_l_hot_tokens(w144e::kDefaultHotVramBudget346MiB, 8, 0, false) == 32768u,
          "346.4 MiB K4V2 L_full == 32,768");
    check(w144e::compute_l_hot_tokens(w144e::kDefaultHotVramBudget346MiB, 8, 0, true) == 49152u,
          "346.4 MiB K2V2 L_full == 49,152");
    check(w144e::compute_l_hot_tokens(w144e::kDefaultHotVramBudget346MiB, 3, 4096, false) == 82560u,
          "346.4 MiB K4V2 n3_4K == 82,560");
    check(w144e::compute_l_hot_tokens(w144e::kDefaultHotVramBudget346MiB, 3, 4096, true) == 123904u,
          "346.4 MiB K2V2 n3_4K == 123,904");

    check(w144e::compute_l_hot_tokens(w144e::kDefaultHotVramBudget451MiB, 8, 0, false) == 42624u,
          "451.0 MiB K4V2 L_full == 42,624");
    check(w144e::compute_l_hot_tokens(w144e::kDefaultHotVramBudget451MiB, 3, 4096, false) == 108992u,
          "451.0 MiB K4V2 n3_4K == 108,992 (Neon #3 exact)");
    check(w144e::compute_l_hot_tokens(w144e::kDefaultHotVramBudget451MiB, 8, 0, true) == 63936u,
          "451.0 MiB K2V2 L_full == 63,936");
    check(w144e::compute_l_hot_tokens(w144e::kDefaultHotVramBudget451MiB, 3, 4096, true) == 163456u,
          "451.0 MiB K2V2 n3_4K == 163,456");

    // 4x1M gross index footprint @ n_ret=3 << 384 MiB pool (~84.6 MiB)
    const double idx_n3_1m = w144e::estimate_pro7_idx_mib(3, 1024000u, 4u);
    check(idx_n3_1m > 80.0 && idx_n3_1m < 88.0 && idx_n3_1m <= 384.0,
          "4x1M n_ret=3 Pro-VII idx ~= 84.6 MiB <= 384 MiB");

    // Smooth curve progression on 451 MiB K4V2/K2V2: 4K/16K/32K -> 64K -> 96K -> 128K -> 1M
    const auto c4k = w144e::schedule_smooth_nope_dsa(451.0, false, 4096u);
    const auto c32k = w144e::schedule_smooth_nope_dsa(451.0, false, 32768u);
    const auto c64k = w144e::schedule_smooth_nope_dsa(451.0, false, 65536u);
    const auto c96k = w144e::schedule_smooth_nope_dsa(451.0, false, 98304u);
    const auto c128k = w144e::schedule_smooth_nope_dsa(451.0, false, 131072u);
    const auto c1m = w144e::schedule_smooth_nope_dsa(451.0, false, 1024000u);

    check(c4k.n_ret == 8 && c4k.spill_flag == 0 && w144e::verify_ctrl_crc(c4k), "4K => (8, full, 0)");
    check(c32k.n_ret == 8 && c32k.spill_flag == 0 && w144e::verify_ctrl_crc(c32k), "32K => (8, full, 0)");
    check(c64k.n_ret == 5 && c64k.spill_flag == 0 && c64k.prev_w_loc == 4096u, "64K => (5, 4096, 0)");
    check(c96k.n_ret == 3 && c96k.spill_flag == 0 && c96k.prev_w_loc == 8192u, "96K => (3, 8192, 0)");
    check(c128k.n_ret == 3 && c128k.spill_flag == 1 && c128k.prev_w_loc == 4096u, "128K => (3, 4096, 1)");
    check(c1m.n_ret == 3 && c1m.spill_flag == 1 && c1m.prev_w_loc == 4096u, "1M => (3, 4096, 1)");

    // CRC-32 detects single-bit corruption anywhere in the 64 B struct
    auto tampered = c64k;
    tampered.n_ret ^= 1u;
    check(!w144e::verify_ctrl_crc(tampered), "CRC detects n_ret bit flip");
    auto tampered_w = c64k;
    tampered_w.w_loc[3] += 64u;
    check(!w144e::verify_ctrl_crc(tampered_w), "CRC detects w_loc bit flip");

    // Disabled flag keeps static 8/8 full-window & invalid budget fails closed
    const auto c_off = w144e::schedule_smooth_nope_dsa(451.0, false, 65536u,
                                                       w144e::kHystStateFull, 2048u, 4u, false);
    check(c_off.n_ret == 8 && (c_off.flags & w144e::kCtrlFlagEnabled) == 0u &&
              w144e::verify_ctrl_crc(c_off),
          "disabled flag preserves static 8/8");
    const auto c_nan = w144e::schedule_smooth_nope_dsa(
        std::numeric_limits<double>::quiet_NaN(), false, 16384u);
    check((c_nan.flags & w144e::kCtrlFlagFailClosed) != 0u && c_nan.spill_flag == 1u &&
              w144e::verify_ctrl_crc(c_nan),
          "NaN VRAM budget fails closed with valid CRC");
}

static void test_hysteresis_chatter_reduction() {
    // 400 deterministic jitter steps +-1500 tokens around L_full (42,624 on 451 MiB K4V2/K2V2)
    constexpr uint32_t kLFull = 42624u;
    constexpr int kSteps = 400;

    uint64_t rng = 0xcafebabe01234567ULL;
    auto count_flips = [&](uint32_t hyst_tok) -> int {
        uint8_t state = w144e::kHystStateFull;
        uint8_t prev_n = 8u;
        uint32_t prev_w = 0u;
        int flips = 0;
        uint64_t s = rng;
        for (int i = 0; i < kSteps; ++i) {
            s = w144e::splitmix64_mix(s);
            const int32_t jitter = static_cast<int32_t>(s % 3001ULL) - 1500;
            const uint32_t l_ctx =
                static_cast<uint32_t>(static_cast<int64_t>(kLFull) + jitter);
            const auto ctrl = w144e::schedule_smooth_nope_dsa(
                451.0, false, l_ctx, state, hyst_tok);
            if (i > 0 && (ctrl.n_ret != prev_n || ctrl.prev_w_loc != prev_w)) {
                ++flips;
            }
            state = ctrl.hyst_state;
            prev_n = ctrl.n_ret;
            prev_w = ctrl.prev_w_loc;
        }
        return flips;
    };

    const int flips_no_hyst = count_flips(0u);
    const int flips_hyst2048 = count_flips(w144e::kDefaultHystTokens);
    const double reduction =
        (flips_no_hyst > 0)
            ? (1.0 - static_cast<double>(flips_hyst2048) / static_cast<double>(flips_no_hyst))
            : 0.0;
    std::printf(
        "[w144e] INV-H30C hysteresis 400-step jitter: no_hyst=%d hyst2048=%d reduction=%.1f%%\n",
        flips_no_hyst, flips_hyst2048, reduction * 100.0);
    check(flips_no_hyst >= 50, "NO_HYST must chatter heavily under +-1500 jitter");
    check(reduction >= 0.75, "Delta_hyst=2048 must reduce flips by >= 75%");
}

static void test_pin_rescue_fold_vs_blind_fold() {
    // Non-finite fail-closed checks
    check(!w144e::should_pin_rescue_layer(true, std::numeric_limits<float>::quiet_NaN()),
          "NaN delta_page fails closed");
    check(!w144e::should_pin_rescue_layer(true, std::numeric_limits<float>::infinity()),
          "Inf delta_page fails closed");
    check(!w144e::should_pin_rescue_layer(true, 0.50f, std::numeric_limits<float>::quiet_NaN()),
          "NaN tau_page fails closed");
    check(!w144e::should_pin_rescue_layer(false, 0.50f, 0.20f),
          "H_q=false must not trigger rescue");
    check(!w144e::should_pin_rescue_layer(true, 0.199f, 0.20f),
          "delta_page < 0.20 must not trigger rescue");
    check(w144e::should_pin_rescue_layer(true, 0.20f, 0.20f),
          "H_q=true && delta_page >= 0.20 triggers rescue");

    // Deterministic migration comparison: 200 trials with a migrating needle on a folded layer
    int blind_survived = 0;
    int rescue_survived = 0;
    constexpr int kTrials = 200;
    uint64_t rng = 0xfeedface11223344ULL;

    for (int t = 0; t < kTrials; ++t) {
        rng = w144e::splitmix64_mix(rng);
        auto ctrl_blind = w144e::schedule_smooth_nope_dsa(451.0, false, 65536u);  // n_ret=5
        auto ctrl_rescue = ctrl_blind;

        bool h_q[w144e::kNDsaLayers] = {};
        float d_page[w144e::kNDsaLayers] = {};
        // Pick one folded layer to host the migrating critical needle.
        int needle_layer = -1;
        for (int i = 0; i < w144e::kNDsaLayers; ++i) {
            if ((ctrl_blind.ret_mask & (1u << i)) == 0u) {
                if (needle_layer < 0) needle_layer = i;
                d_page[i] = 0.05f;
            }
        }
        check(needle_layer >= 0, "64K schedule must have at least one folded layer");
        // Critical needle signal: H_q fires on 95% of trials, delta_page in [0.22, 0.55].
        h_q[needle_layer] = ((rng % 100ULL) < 95ULL);
        d_page[needle_layer] = 0.22f + static_cast<float>((rng >> 8) % 34ULL) * 0.01f;

        const uint16_t rescued =
            w144e::apply_pin_rescue_fold(&ctrl_rescue, h_q, d_page, 0.20f);
        check(w144e::verify_ctrl_crc(ctrl_rescue), "CRC stays valid after PIN_RESCUE_FOLD");
        if (h_q[needle_layer]) {
            check(rescued == 1u, "critical needle layer must be rescued");
            check(ctrl_rescue.w_loc[needle_layer] == 0u, "rescued layer kept full-window");
            ++rescue_survived;
        }
        // BLIND_FOLD always loses needles outside W_loc=4096 when layer is folded.
        if (ctrl_blind.w_loc[needle_layer] == 0u) ++blind_survived;
    }
    check(rescue_survived > blind_survived + 150, "PIN_RESCUE dramatically beats BLIND_FOLD");
    std::printf("[w144e] INV-H30C migration: blind=%d/%d pin_rescue=%d/%d\n",
                blind_survived, kTrials, rescue_survived, kTrials);
}

// -----------------------------------------------------------------------------
// Settings registry contract: 2 new default-"0" Bool flags, 0 duplicates
// -----------------------------------------------------------------------------
static void test_settings_registry_flags() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dupes = 0;
    for (const auto& s : reg) {
        if (!seen.insert(s.name).second) ++dupes;
    }
    check(dupes == 0, "settings_registry.hpp must have 0 duplicate flag names");

    const auto* f1 = hf::settings::find_spec("NEFON_B4_VCACHE_SHARED_RCU_TRIE");
    const auto* f2 = hf::settings::find_spec("NEFON_B4_SMOOTH_NOPE_DSA_NRET");
    check(f1 != nullptr && f1->type == hf::settings::Type::Bool &&
              std::string(f1->default_value) == "0",
          "NEFON_B4_VCACHE_SHARED_RCU_TRIE registered as Bool default \"0\"");
    check(f2 != nullptr && f2->type == hf::settings::Type::Bool &&
              std::string(f2->default_value) == "0",
          "NEFON_B4_SMOOTH_NOPE_DSA_NRET registered as Bool default \"0\"");
}

int main() {
    test_rcu_budget_guards();
    test_rcu_staleness_2000_steps();
    test_rcu_adversarial_poison_tvd0();
    test_rcu_multithread_4r_1w();
    test_smooth_nope_dsa_boundaries_and_crc();
    test_hysteresis_chatter_reduction();
    test_pin_rescue_fold_vs_blind_fold();
    test_settings_registry_flags();
    std::printf("[PASS] test_w144_e_rcu_vcache_trie_and_dyn_nret_cpu: %d checks OK\n", g_checks);
    return 0;
}
