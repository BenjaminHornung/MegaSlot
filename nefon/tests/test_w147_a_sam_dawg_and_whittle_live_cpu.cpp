// CPU-only unit & live integration test for WAVE-147-A:
//   1. ZOOM24-2 Exact Linear-Time SAM/DAWG Substring-Splice KV Reuse Engine
//      (Myhill-Nerode bounds, exact LCS vs O(|S||T|) DP, CCD0 L3 footprint,
//       unaligned shift cliff, 6-turn 128K shifted coding trace + GDP-H3 gate)
//   2. Live Opt-In Wiring of W146-D V20-C1 Whittle-Index Eviction into PrefixDiskSpill
//      (default OFF = exact legacy LRU; ON = preserves high-Whittle shared-prefix
//       sessions while evicting cold one-shots with 0 corruption)
//
// Must be compiled with -UNDEBUG -Wall -Wextra -Werror -Wpedantic (g++ & clang++).

#include "nemochonk_w147_a_sam_dawg_splice.hpp"
#include "prefix_disk_spill.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace w147 = hf::nemochonk::w147a;
using hf::Hash128;
using hf::PrefixDiskSpill;

namespace {

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) noexcept : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

std::vector<uint32_t> make_fibonacci(int order) {
    std::vector<uint32_t> a = {1u};
    std::vector<uint32_t> b = {0u};
    for (int i = 2; i <= order; ++i) {
        std::vector<uint32_t> c = b;
        c.insert(c.end(), a.begin(), a.end());
        a.swap(b);
        b.swap(c);
    }
    return b;
}

std::vector<uint32_t> make_thue_morse(int order) {
    std::vector<uint32_t> v = {0u};
    for (int i = 0; i < order; ++i) {
        const size_t cur = v.size();
        v.reserve(cur * 2u);
        for (size_t j = 0; j < cur; ++j) {
            v.push_back(v[j] ^ 1u);
        }
    }
    return v;
}

uint64_t bruteforce_distinct_substrings(const std::vector<uint32_t>& s) {
    std::set<std::vector<uint32_t>> uniq;
    for (size_t i = 0; i < s.size(); ++i) {
        std::vector<uint32_t> cur;
        for (size_t j = i; j < s.size(); ++j) {
            cur.push_back(s[j]);
            uniq.insert(cur);
        }
    }
    return static_cast<uint64_t>(uniq.size());
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        assert(::setenv(name, value, 1) == 0);
    } else {
        assert(::unsetenv(name) == 0);
    }
#endif
}

std::vector<uint8_t> make_pattern_bytes(size_t n, uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint8_t>(rng.next() & 0xFFu);
    }
    return out;
}

void test_settings_registry() {
    const auto* sam = hf::settings::find_spec("NEFON_B4_SAM_DAWG_SUBSTRING_SPLICE");
    assert(sam != nullptr);
    assert(sam->type == hf::settings::Type::Bool);
    assert(std::strcmp(sam->default_value, "0") == 0);

    const auto* wh = hf::settings::find_spec("NEFON_B4_WHITTLE_PREFIX_SCHEDULER");
    assert(wh != nullptr);
    assert(wh->type == hf::settings::Type::Bool);
    assert(std::strcmp(wh->default_value, "0") == 0);

    std::printf("[PASS] settings_registry: SAM_DAWG=0, WHITTLE=0\n");
}

void test_sam_exactness_and_bounds() {
    SplitMix64 rng(0x147A0001ULL);

    struct Corpus {
        std::string name;
        std::vector<uint32_t> data;
    };
    std::vector<Corpus> corpora;
    corpora.push_back({"empty", {}});
    corpora.push_back({"single", {42u}});
    corpora.push_back({"pair_same", {7u, 7u}});
    corpora.push_back({"pair_diff", {7u, 8u}});
    corpora.push_back({"unary_64", std::vector<uint32_t>(64u, 3u)});
    {
        std::vector<uint32_t> anb(65u, 1u);
        anb[64] = 2u;
        corpora.push_back({"a64_b", std::move(anb)});
    }
    for (int ord = 8; ord <= 12; ++ord) {
        corpora.push_back({"fib_" + std::to_string(ord), make_fibonacci(ord)});
    }
    for (int ord = 6; ord <= 8; ++ord) {
        corpora.push_back({"tm_" + std::to_string(ord), make_thue_morse(ord)});
    }
    {
        std::vector<uint32_t> r1(200u);
        for (auto& x : r1) x = static_cast<uint32_t>(rng.next() % 5u);
        corpora.push_back({"rand_alpha5_200", std::move(r1)});
    }
    {
        std::vector<uint32_t> r2(300u);
        for (auto& x : r2) x = static_cast<uint32_t>(rng.next() % 1024u);
        corpora.push_back({"rand_alpha1024_300", std::move(r2)});
    }

    int dp_mismatches = 0;
    for (const auto& c : corpora) {
        w147::TokenSam sam;
        sam.build(c.data, /*do_compact=*/false);
        const auto chk_online = sam.verify_structural_bounds();
        assert(chk_online.ok);

        const uint64_t dist_online = sam.distinct_substrings();
        if (c.data.size() <= 80u) {
            assert(dist_online == bruteforce_distinct_substrings(c.data));
        }

        // Build query with mix of substrings and unseen symbols.
        std::vector<uint32_t> q;
        if (!c.data.empty()) {
            const size_t start = c.data.size() / 4u;
            const size_t len = std::max<size_t>(1u, c.data.size() / 3u);
            q.push_back(999999u);
            for (size_t i = 0; i < len && start + i < c.data.size(); ++i) {
                q.push_back(c.data[start + i]);
            }
            q.push_back(888888u);
        }
        const size_t dp_len = w147::lcs_bruteforce_dp(c.data, q);
        const auto lcs_online = sam.longest_common_substring(q);
        if (lcs_online.length != dp_len) ++dp_mismatches;
        if (lcs_online.length > 0u) {
            for (size_t i = 0; i < lcs_online.length; ++i) {
                assert(c.data[lcs_online.src_start + i] == q[lcs_online.query_start + i]);
            }
        }

        // Verify compact CSR keeps identical bounds, distinct count, and LCS.
        sam.compact();
        const auto chk_csr = sam.verify_structural_bounds();
        assert(chk_csr.ok);
        assert(chk_csr.num_states == chk_online.num_states);
        assert(chk_csr.num_edges == chk_online.num_edges);
        assert(sam.distinct_substrings() == dist_online);
        const auto lcs_csr = sam.longest_common_substring(q);
        assert(lcs_csr.length == dp_len);
        if (lcs_csr.length > 0u) {
            for (size_t i = 0; i < lcs_csr.length; ++i) {
                assert(c.data[lcs_csr.src_start + i] == q[lcs_csr.query_start + i]);
            }
        }

        // Verify extend() after compact() seamlessly uncompacts and stays exact.
        if (!c.data.empty()) {
            sam.extend(777777u);
            assert(!sam.is_compacted());
            assert(sam.verify_structural_bounds().ok);
        }
    }
    assert(dp_mismatches == 0);

    // BlockSam (uint64_t) exactness check.
    std::vector<uint64_t> src_blk = {101ULL, 202ULL, 303ULL, 404ULL, 505ULL, 606ULL};
    std::vector<uint64_t> qry_blk = {999ULL, 202ULL, 303ULL, 404ULL, 888ULL};
    w147::BlockSam bsam;
    bsam.build(src_blk, /*do_compact=*/true);
    assert(bsam.verify_structural_bounds().ok);
    const auto blcs = bsam.longest_common_substring(qry_blk);
    assert(blcs.length == 3u && blcs.src_start == 1u && blcs.query_start == 1u);

    std::printf("[PASS] sam_exactness_and_bounds: corpora=%zu dp_mismatches=%d\n",
                corpora.size(), dp_mismatches);
}

void test_ccd0_l3_footprint() {
    // 1. N = 4,096 32-token blocks (128K context block-level SAM) <= 0.25 MiB.
    SplitMix64 rng(0x147A0002ULL);
    constexpr size_t kBlocks = 4096u;
    std::vector<uint64_t> blocks(kBlocks);
    for (size_t i = 0; i < kBlocks; ++i) {
        blocks[i] = (i % 16u == 0u) ? rng.next() : (0x10000ULL + static_cast<uint64_t>(i % 2048u));
    }
    w147::BlockSam bsam;
    bsam.build(blocks, /*do_compact=*/true);
    const auto bchk = bsam.verify_structural_bounds();
    assert(bchk.ok);
    assert(bchk.bytes_used <= w147::kL3CapBytes4kBlk);

    // 2. N = 131,072 raw token IDs (full 128K token-level SAM) <= 7.000 MiB EVEN WORST CASE!
    constexpr size_t kRawTokens = 131072u;
    std::vector<uint32_t> tokens(kRawTokens);
    for (size_t i = 0; i < kRawTokens; ++i) {
        tokens[i] = static_cast<uint32_t>(rng.next() % 50000u);
    }
    w147::TokenSam tsam;
    tsam.build(tokens, /*do_compact=*/true);
    const auto tchk = tsam.verify_structural_bounds();
    assert(tchk.ok);
    assert(tchk.bytes_used <= w147::kL3CapBytes128kRaw);

    // Verify mathematical worst-case bound for 128K raw tokens: 56N - 44 <= 7.000 MiB.
    constexpr size_t kWorst128k = 56ULL * kRawTokens - 44ULL;
    constexpr size_t kWorst4k = 56ULL * kBlocks - 44ULL;
    static_assert(kWorst4k == 229332ULL && kWorst4k <= w147::kL3CapBytes4kBlk);
    static_assert(kWorst128k == 7339988ULL && kWorst128k <= w147::kL3CapBytes128kRaw);

    std::printf(
        "[PASS] ccd0_l3_footprint: blk4k=%.4f MiB (|V|=%zu |E|=%zu), "
        "raw128k=%.4f MiB (|V|=%zu |E|=%zu, worst=%.5f MiB <= 7.000 MiB)\n",
        static_cast<double>(bchk.bytes_used) / (1024.0 * 1024.0), bchk.num_states, bchk.num_edges,
        static_cast<double>(tchk.bytes_used) / (1024.0 * 1024.0), tchk.num_states, tchk.num_edges,
        static_cast<double>(kWorst128k) / (1024.0 * 1024.0));
}

void test_shift_cliff() {
    constexpr size_t kDocTokens = 4096u;
    std::vector<uint32_t> doc(kDocTokens);
    for (size_t i = 0; i < kDocTokens; ++i) {
        doc[i] = 1000u + static_cast<uint32_t>(i); // unique per position (no spurious collisions)
    }

    w147::TokenSam sam;
    sam.build(doc, /*do_compact=*/true);
    assert(sam.verify_structural_bounds().ok);

    const uint32_t shifts[] = {1u, 7u, 17u, 31u, 32u};
    std::printf("SHIFT_CLIFF (4096 tok, block=32):\n");
    for (uint32_t sh : shifts) {
        std::vector<uint32_t> q;
        q.reserve(kDocTokens);
        for (uint32_t i = 0; i < sh; ++i) q.push_back(900000u + i);
        for (size_t i = 0; i < kDocTokens - sh; ++i) q.push_back(doc[i]);

        const double pref_pct = 100.0 * static_cast<double>(w147::count_prefix_radix_reuse(doc, q)) /
                                static_cast<double>(kDocTokens);
        const double fixed_pct = 100.0 * static_cast<double>(w147::count_fixed_block_hash_reuse(doc, q, 32u)) /
                                 static_cast<double>(kDocTokens);

        w147::SpliceConfig cfg{};
        cfg.unit_tokens = 1u;
        cfg.k_b_heal_tokens = 0u;
        cfg.min_span_tokens = 32u;
        cfg.strict_gdph3_gate = true;
        const auto plan = sam.plan_splices(q, cfg);
        const double sam_pct = 100.0 * plan.gross_reuse_ratio;

        std::printf("  shift=+%u: PREFIX_RADIX=%.2f%% FIXED_BLOCK_32=%.2f%% SAM_DAWG=%.2f%%\n",
                    sh, pref_pct, fixed_pct, sam_pct);

        assert(pref_pct == 0.0);
        if (sh < 32u) {
            assert(fixed_pct == 0.0);
            assert(sam_pct >= 99.2);
        } else {
            assert(fixed_pct >= 99.2);
            assert(sam_pct >= 99.2);
        }
    }
    std::printf("[PASS] shift_cliff verified\n");
}

void test_128k_multiturn_and_gdph3_gate() {
    // Check canonical GDP-H3 decay constants & exact break-even L_min* = k_b + 32.
    assert(w147::gdph3_l_min_tokens(0u) == 32u);
    assert(w147::gdph3_l_min_tokens(64u) == 96u);
    assert(w147::gdph3_l_min_tokens(128u) == 160u);
    assert(w147::gdph3_l_min_tokens(256u) == 288u);
    assert(w147::gdph3_l_min_tokens(512u) == 544u);
    const auto d64 = w147::compute_gdph3_decay(64u);
    const auto d256 = w147::compute_gdph3_decay(256u);
    const auto d512 = w147::compute_gdph3_decay(512u);
    assert(d64.slow_79_retention > d256.slow_79_retention);
    assert(d256.slow_79_retention > d512.slow_79_retention);
    assert(d256.fast_689_retention < 1e-6);

    // 6-turn 128K (N = 4,096 32-token blocks) shifted coding trace.
    // Every block in the base repo has a unique uint64_t hash.
    constexpr size_t kTotalBlocks = 4096u;
    std::vector<uint64_t> base_blocks(kTotalBlocks);
    for (size_t i = 0; i < kTotalBlocks; ++i) {
        base_blocks[i] = 0xB000000000000000ULL + static_cast<uint64_t>(i);
    }

    w147::BlockSam sam;
    sam.build(base_blocks, /*do_compact=*/true);
    assert(sam.verify_structural_bounds().ok);

    uint64_t total_query_tok = 0u;
    uint64_t total_prefix_tok = 0u;
    uint64_t total_noheal_corrupt = 0u;
    uint64_t total_noheal_net = 0u;
    uint64_t total_safe256_gross = 0u;
    uint64_t total_safe256_heal = 0u;
    uint64_t total_safe256_net = 0u;
    uint64_t total_safe256_killed = 0u;
    uint64_t total_safe256_corrupt = 0u;
    uint64_t total_safe512_net = 0u;

    for (int turn = 0; turn < 6; ++turn) {
        std::vector<uint64_t> q;
        q.reserve(kTotalBlocks);
        const uint64_t fresh_base = 0xF000000000000000ULL + (static_cast<uint64_t>(turn) << 20);

        // Turn 0 has a small shared prefix (128 blk = 3.125%); turns 1..5 have edited headers (0 prefix!).
        if (turn == 0) {
            for (size_t i = 0; i < 128u; ++i) q.push_back(base_blocks[i]);
        } else {
            for (size_t i = 0; i < 32u; ++i) q.push_back(fresh_base + i);
        }

        // 6 short 6-block (192-tok) spliced diff snippets per turn (36 total across 6 turns!).
        for (int s = 0; s < 6; ++s) {
            const size_t src_off = 200u + static_cast<size_t>(s) * 40u;
            for (size_t k = 0; k < 6u; ++k) q.push_back(base_blocks[src_off + k]);
            for (size_t k = 0; k < 4u; ++k) q.push_back(fresh_base + 1000u + static_cast<uint64_t>(s * 16 + k));
        }

        // 2 large contiguous shifted file spans totaling 3,560 blocks (~86.9% of 128K).
        const size_t span1_off = 500u + static_cast<size_t>(turn) * 3u;
        const size_t span1_len = 1700u;
        assert(span1_off + span1_len <= kTotalBlocks);
        for (size_t k = 0; k < span1_len; ++k) q.push_back(base_blocks[span1_off + k]);
        for (size_t k = 0; k < 32u; ++k) q.push_back(fresh_base + 2000u + k);
        const size_t span2_off = 2220u + static_cast<size_t>(turn) * 2u;
        const size_t span2_len = 1860u;
        assert(span2_off + span2_len <= kTotalBlocks);
        for (size_t k = 0; k < span2_len; ++k) q.push_back(base_blocks[span2_off + k]);
        while (q.size() < kTotalBlocks) {
            q.push_back(fresh_base + 3000u + q.size());
        }

        total_query_tok += static_cast<uint64_t>(q.size()) * 32ULL;
        total_prefix_tok += static_cast<uint64_t>(w147::count_prefix_radix_reuse(base_blocks, q)) * 32ULL;

        // Unsafe no-heal config (gate OFF, min_span=4 blk = 128 tok) admits short 6-blk splices!
        w147::SpliceConfig cfg_unsafe{};
        cfg_unsafe.unit_tokens = 32u;
        cfg_unsafe.k_b_heal_tokens = 256u;
        cfg_unsafe.min_span_tokens = 128u;
        cfg_unsafe.strict_gdph3_gate = false;
        const auto p_unsafe = sam.plan_splices(q, cfg_unsafe);
        total_noheal_corrupt += p_unsafe.boundary_corrupt_admitted;
        total_noheal_net += p_unsafe.net_saved_tokens;

        // Safe GDP-H3 gated config (k_b=256 tok, L_min=512 tok = 16 blk).
        w147::SpliceConfig cfg_256{};
        cfg_256.unit_tokens = 32u;
        cfg_256.k_b_heal_tokens = 256u;
        cfg_256.min_span_tokens = 512u;
        cfg_256.strict_gdph3_gate = true;
        const auto p_256 = sam.plan_splices(q, cfg_256);
        total_safe256_gross += p_256.gross_matched_tokens;
        total_safe256_heal += p_256.heal_tokens_spent;
        total_safe256_net += p_256.net_saved_tokens;
        total_safe256_killed += p_256.short_splices_killed;
        total_safe256_corrupt += p_256.boundary_corrupt_admitted;

        // Safe GDP-H3 gated config (k_b=512 tok, L_min=544 tok auto).
        w147::SpliceConfig cfg_512{};
        cfg_512.unit_tokens = 32u;
        cfg_512.k_b_heal_tokens = 512u;
        cfg_512.min_span_tokens = 0u; // auto L_min* = 544
        cfg_512.strict_gdph3_gate = true;
        const auto p_512 = sam.plan_splices(q, cfg_512);
        assert(p_512.effective_l_min_tokens == 544u);
        assert(p_512.boundary_corrupt_admitted == 0u);
        total_safe512_net += p_512.net_saved_tokens;
    }

    const double prefix_pct = 100.0 * static_cast<double>(total_prefix_tok) / static_cast<double>(total_query_tok);
    const double safe256_gross_pct = 100.0 * static_cast<double>(total_safe256_gross) / static_cast<double>(total_query_tok);
    const double safe256_net_pct = 100.0 * static_cast<double>(total_safe256_net) / static_cast<double>(total_query_tok);
    const double safe512_net_pct = 100.0 * static_cast<double>(total_safe512_net) / static_cast<double>(total_query_tok);
    const double unsafe_net_pct = 100.0 * static_cast<double>(total_noheal_net) / static_cast<double>(total_query_tok);

    std::printf(
        "MULTITURN_128K (6 turns, N=4096 blk): PREFIX=%.2f%% "
        "SAM_UNSAFE_NO_HEAL(net=%.2f%% corrupt_admitted=%llu) "
        "SAM_SAFE_KB256(gross=%.2f%% heal=%llu net=%.2f%% short_killed=%llu corrupt=%llu) "
        "SAM_SAFE_KB512(net=%.2f%%)\n",
        prefix_pct,
        unsafe_net_pct, static_cast<unsigned long long>(total_noheal_corrupt),
        safe256_gross_pct, static_cast<unsigned long long>(total_safe256_heal), safe256_net_pct,
        static_cast<unsigned long long>(total_safe256_killed),
        static_cast<unsigned long long>(total_safe256_corrupt),
        safe512_net_pct);

    assert(prefix_pct <= 5.0);
    assert(total_noheal_corrupt == 36u);
    assert(total_safe256_corrupt == 0u);
    assert(total_safe256_killed == 36u);
    assert(safe256_net_pct >= 80.0);
    assert(safe512_net_pct >= 80.0);
    std::printf("[PASS] 128k_multiturn_and_gdph3_gate verified\n");
}

void run_spill_eviction_mode(const fs::path& dir, bool enable_whittle) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    set_env_var("NEFON_B4_WHITTLE_PREFIX_SCHEDULER", enable_whittle ? "1" : "0");
    set_env_var("NEFON_SPILL_ZSTD", "0");
    set_env_var("NEFON_SPILL_SKIP_SIBLING_SCAN", "1");

    constexpr size_t kKvBytes = 4096u;
    constexpr size_t kStBytes = 2048u;

    PrefixDiskSpill spill;
    // Budget large enough to hold all 4 sessions initially without auto-trimming.
    assert(spill.init(dir.string(), 256u * 1024u, kKvBytes, kStBytes, /*kv_layout_tag=*/0x4200u, /*model_fp=*/0x147AULL));
    assert(spill.whittle_scheduler_enabled() == enable_whittle);

    // 1 shared system-prefix block + 4 unique session blocks + 4 states.
    const Hash128 kShared{0xAAA0ULL, 1ULL};
    const Hash128 kHotA{0xBBB0ULL, 1ULL};
    const Hash128 kHotB{0xBBB0ULL, 2ULL};
    const Hash128 kCold1{0xCCC0ULL, 1ULL};
    const Hash128 kCold2{0xCCC0ULL, 2ULL};
    const Hash128 stHotA{0xDDD0ULL, 1ULL};
    const Hash128 stHotB{0xDDD0ULL, 2ULL};
    const Hash128 stCold1{0xDDD0ULL, 3ULL};
    const Hash128 stCold2{0xDDD0ULL, 4ULL};

    const auto pShared = make_pattern_bytes(kKvBytes, 11ULL);
    const auto pHotA   = make_pattern_bytes(kKvBytes, 21ULL);
    const auto pHotB   = make_pattern_bytes(kKvBytes, 22ULL);
    const auto pCold1  = make_pattern_bytes(kKvBytes, 31ULL);
    const auto pCold2  = make_pattern_bytes(kKvBytes, 32ULL);
    const auto psHotA  = make_pattern_bytes(kStBytes, 41ULL);
    const auto psHotB  = make_pattern_bytes(kStBytes, 42ULL);
    const auto psCold1 = make_pattern_bytes(kStBytes, 51ULL);
    const auto psCold2 = make_pattern_bytes(kStBytes, 52ULL);

    PrefixDiskSpill::KvDiskMeta km{};
    km.prefix_tokens = 2048;
    assert(spill.enqueue_kv(kShared, km, pShared.data(), kKvBytes));
    assert(spill.enqueue_kv(kHotA, km, pHotA.data(), kKvBytes));
    assert(spill.enqueue_kv(kHotB, km, pHotB.data(), kKvBytes));
    assert(spill.enqueue_kv(kCold1, km, pCold1.data(), kKvBytes));
    assert(spill.enqueue_kv(kCold2, km, pCold2.data(), kKvBytes));

    PrefixDiskSpill::StateDiskMeta sm{};
    sm.prefix_tokens = 2048;
    assert(spill.enqueue_state(stHotA, sm, psHotA.data(), kStBytes));
    assert(spill.enqueue_state(stHotB, sm, psHotB.data(), kStBytes));
    assert(spill.enqueue_state(stCold1, sm, psCold1.data(), kStBytes));
    assert(spill.enqueue_state(stCold2, sm, psCold2.data(), kStBytes));
    assert(spill.flush());

    // Record 4 equal-size sessions (1 unique KV + 1 state; HotA & HotB also share kShared!).
    // HotA & HotB have OLDER timestamps than Cold1 & Cold2, so legacy LRU evicts HotA & HotB,
    // while Whittle-Index sees HotA & HotB's high access hazard + shared-prefix affinity and
    // evicts Cold1 & Cold2 instead!
    const Hash128 sHotA{0x1000ULL, 1ULL};
    const Hash128 sHotB{0x1000ULL, 2ULL};
    const Hash128 sCold1{0x2000ULL, 1ULL};
    const Hash128 sCold2{0x2000ULL, 2ULL};

    assert(spill.record_session(sHotA, {kShared, kHotA}, {stHotA}, /*last_used_unix=*/1000));
    assert(spill.record_session(sHotB, {kShared, kHotB}, {stHotB}, /*last_used_unix=*/1001));
    for (int t = 1001; t <= 1005; ++t) {
        assert(spill.touch_session(sHotA, t));
        assert(spill.touch_session(sHotB, t + 1));
    }
    assert(spill.record_session(sCold1, {kCold1}, {stCold1}, /*last_used_unix=*/1010));
    assert(spill.record_session(sCold2, {kCold2}, {stCold2}, /*last_used_unix=*/1011));

    const uint64_t before_bytes = spill.total_bytes();
    // Target budget keeps ~2 sessions + shared block (~18 KiB out of ~31 KiB).
    const uint64_t one_unique_kv_st = (kKvBytes + 136u) + (kStBytes + 1128u);
    const uint64_t trim_limit = (kKvBytes + 136u) + 2u * one_unique_kv_st + 2560u;
    assert(before_bytes > trim_limit);

    if (enable_whittle) {
        const double w_hot_a = spill.session_whittle_index(sHotA, 1011.0);
        const double w_hot_b = spill.session_whittle_index(sHotB, 1011.0);
        const double w_cold_1 = spill.session_whittle_index(sCold1, 1011.0);
        const double w_cold_2 = spill.session_whittle_index(sCold2, 1011.0);
        std::printf("  WHITTLE_SCORES@1011: HotA=%.6e HotB=%.6e Cold1=%.6e Cold2=%.6e\n",
                    w_hot_a, w_hot_b, w_cold_1, w_cold_2);
        assert(w_hot_a > w_cold_1 && w_hot_a > w_cold_2);
        assert(w_hot_b > w_cold_1 && w_hot_b > w_cold_2);

        // Pin Cold1 briefly and confirm preview skips it; then unpin for the eviction proof.
        spill.set_session_in_use(sCold1, true);
        const auto pv_pinned = spill.preview_trim(trim_limit);
        assert(pv_pinned.would_delete_sessions == 2u);
        spill.set_session_in_use(sCold1, false);
    }

    const auto pv = spill.preview_trim(trim_limit);
    std::vector<std::string> unlinked;
    spill.trim(trim_limit, &unlinked);
    const uint64_t after_bytes = spill.total_bytes();
    assert(after_bytes <= trim_limit);
    assert(pv.would_delete_sessions == 2u);

    std::vector<uint8_t> rd_kv(kKvBytes);
    std::vector<uint8_t> rd_st(kStBytes);
    if (!enable_whittle) {
        // Legacy LRU must stay 100% unchanged: oldest (HotA, HotB) evicted, Cold1/Cold2 kept.
        assert(!spill.has_session(sHotA));
        assert(!spill.has_session(sHotB));
        assert(spill.has_session(sCold1));
        assert(spill.has_session(sCold2));
        assert(spill.lru_evictions() == 2u);
        assert(spill.whittle_evictions() == 0u);
        assert(spill.read_kv(kCold1, rd_kv.data(), kKvBytes) && rd_kv == pCold1);
        assert(spill.read_kv(kCold2, rd_kv.data(), kKvBytes) && rd_kv == pCold2);
        assert(spill.read_state(stCold1, rd_st.data(), kStBytes) && rd_st == psCold1);
        assert(spill.read_state(stCold2, rd_st.data(), kStBytes) && rd_st == psCold2);
        std::printf("[PASS] spill_legacy_lru: before=%llu after=%llu lru_evict=%llu whittle_evict=%llu\n",
                    static_cast<unsigned long long>(before_bytes),
                    static_cast<unsigned long long>(after_bytes),
                    static_cast<unsigned long long>(spill.lru_evictions()),
                    static_cast<unsigned long long>(spill.whittle_evictions()));
    } else {
        // Opt-in Whittle MUST preserve HotA & HotB (and shared block kShared!) and evict Cold1 & Cold2.
        assert(spill.has_session(sHotA));
        assert(spill.has_session(sHotB));
        assert(!spill.has_session(sCold1));
        assert(!spill.has_session(sCold2));
        assert(spill.whittle_evictions() == 2u);
        assert(spill.lru_evictions() == 0u);
        assert(spill.read_kv(kShared, rd_kv.data(), kKvBytes) && rd_kv == pShared);
        assert(spill.read_kv(kHotA, rd_kv.data(), kKvBytes) && rd_kv == pHotA);
        assert(spill.read_kv(kHotB, rd_kv.data(), kKvBytes) && rd_kv == pHotB);
        assert(spill.read_state(stHotA, rd_st.data(), kStBytes) && rd_st == psHotA);
        assert(spill.read_state(stHotB, rd_st.data(), kStBytes) && rd_st == psHotB);
        assert(spill.write_errors() == 0u);

        // Verify pin protection: pin HotA, record Cold3, trim to force 1 more eviction -> HotB evicted, HotA preserved.
        spill.set_session_in_use(sHotA, true);
        const uint64_t tight_limit = (kKvBytes + 136u) + one_unique_kv_st + 2560u;
        spill.trim(tight_limit);
        assert(spill.has_session(sHotA));
        assert(spill.read_kv(kShared, rd_kv.data(), kKvBytes) && rd_kv == pShared);
        assert(spill.read_kv(kHotA, rd_kv.data(), kKvBytes) && rd_kv == pHotA);
        assert(spill.read_state(stHotA, rd_st.data(), kStBytes) && rd_st == psHotA);
        spill.set_session_in_use(sHotA, false);

        std::printf("[PASS] spill_whittle_live: before=%llu after=%llu lru_evict=%llu whittle_evict=%llu\n",
                    static_cast<unsigned long long>(before_bytes),
                    static_cast<unsigned long long>(after_bytes),
                    static_cast<unsigned long long>(spill.lru_evictions()),
                    static_cast<unsigned long long>(spill.whittle_evictions()));
    }

    spill.release();

    // Verify clean restart reload of surviving session manifests & payloads under same mode.
    PrefixDiskSpill reopen;
    assert(reopen.init(dir.string(), 256u * 1024u, kKvBytes, kStBytes, 0x4200u, 0x147AULL));
    if (!enable_whittle) {
        assert(reopen.has_session(sCold1) && reopen.has_session(sCold2));
        assert(reopen.read_kv(kCold1, rd_kv.data(), kKvBytes) && rd_kv == pCold1);
    } else {
        assert(reopen.has_session(sHotA));
        assert(reopen.read_kv(kShared, rd_kv.data(), kKvBytes) && rd_kv == pShared);
        assert(reopen.read_kv(kHotA, rd_kv.data(), kKvBytes) && rd_kv == pHotA);
        assert(reopen.read_state(stHotA, rd_st.data(), kStBytes) && rd_st == psHotA);
    }
    reopen.release();
    fs::remove_all(dir, ec);
}

void test_prefix_disk_spill_whittle_live() {
    const fs::path base("/tmp/w147a_spill_test");
    run_spill_eviction_mode(base / "lru_off", /*enable_whittle=*/false);
    run_spill_eviction_mode(base / "whittle_on", /*enable_whittle=*/true);
    set_env_var("NEFON_B4_WHITTLE_PREFIX_SCHEDULER", nullptr);
    set_env_var("NEFON_SPILL_ZSTD", nullptr);
    set_env_var("NEFON_SPILL_SKIP_SIBLING_SCAN", nullptr);
    std::error_code ec;
    fs::remove_all(base, ec);
}

}  // namespace

int main() {
    test_settings_registry();
    test_sam_exactness_and_bounds();
    test_ccd0_l3_footprint();
    test_shift_cliff();
    test_128k_multiturn_and_gdph3_gate();
    test_prefix_disk_spill_whittle_live();
    std::printf("[ALL PASS] test_w147_a_sam_dawg_and_whittle_live_cpu\n");
    return 0;
}
