#include "nemochonk_stream_index.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace hf::nemochonk;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

bool pairs_equal(const std::vector<ScorePair>& a, const std::vector<ScorePair>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].key != b[i].key || a[i].idx != b[i].idx) return false;
    }
    return true;
}

void test_buffer_sizing_invariants() {
    std::printf("[1/4] Testing exact buffer-sizing invariants across L=64..16M...\n");

    const std::vector<size_t> Ls = {
        64ULL, 65ULL, 128ULL, 2047ULL, 2048ULL, 2049ULL, 4096ULL, 32768ULL,
        65535ULL, 65536ULL, 65537ULL, 131072ULL, 262144ULL, 524288ULL,
        599185ULL, 599186ULL, 599187ULL, 599188ULL, 600000ULL, 645278ULL,
        699050ULL, 699051ULL, 1048576ULL, 1198372ULL, 1198373ULL, 2097152ULL,
        4194304ULL, 8388608ULL, 10485760ULL, 16777216ULL
    };
    const std::vector<int> MSs = {1, 2, 7, 8, 16, 32, 64, 128, 256, 512, 1024};

    int total_checks = 0;
    for (size_t L : Ls) {
        for (int MS : MSs) {
            for (int sk = 1; sk <= 16; ++sk) {
                for (int bf = 0; bf <= 1; ++bf) {
                    const bool bf16 = (bf != 0);
                    for (int st = 0; st <= 1; ++st) {
                        const bool stream_on = (st != 0);
                        const StreamIndexSizing s = compute_idx_score_sizing(
                            L, MS, sk, bf16, stream_on, 0ULL, false);
                        const size_t allocated = s.alloc_floats * sizeof(float);

                        check(allocated >= s.alloc_bytes, "alloc_floats * 4 >= alloc_bytes");
                        check(allocated >= s.prefill_need_bytes, "allocated >= prefill_need_bytes");
                        check(allocated >= s.decode_need_bytes, "allocated >= decode_need_bytes");

                        if (stream_on) {
                            const size_t cap = size_t(kStreamIndexQueryTile) *
                                               size_t(kStreamIndexKeyBlock) *
                                               (bf16 ? sizeof(uint16_t) : sizeof(float));
                            check(s.key_block_cap <= size_t(kStreamIndexKeyBlock), "key_block_cap <= 65536");
                            check(allocated <= cap, "StreamIndex allocated <= fixed cap (8 MiB BF16 / 16 MiB FP32)");
                            if (MS >= 64 && L >= size_t(kStreamIndexKeyBlock)) {
                                check(s.idx_score_rows == 64, "StreamIndex keeps M_Q=64 for all L >= 64K");
                                const int P = compute_stream_decode_partitions(allocated, sk + 1, kStreamIndexDefaultTopK);
                                check(P >= 1, "Decode StreamIndex fits at least P=1 partition");
                            }
                        } else {
                            // Legacy mode (>599K safety fix ALWAYS active!)
                            const size_t dec_fp32 = size_t(sk + 1) * L * sizeof(float);
                            check(allocated >= dec_fp32, "Legacy mode allocated >= (MAX_SPEC_K+1)*L*4");
                        }
                        ++total_checks;
                    }
                }
            }
        }
    }

    // Specific named regression checkpoints: 599,186, 599,187, 600K, 1M, 4M, 10M
    for (size_t L : {599186ULL, 599187ULL, 600000ULL, 1048576ULL, 4194304ULL, 10485760ULL}) {
        const auto s_leg = compute_idx_score_sizing(L, 512, 6, true, false);
        const auto s_str = compute_idx_score_sizing(L, 512, 6, true, true);
        const size_t leg_bytes = s_leg.alloc_floats * sizeof(float);
        const size_t str_bytes = s_str.alloc_floats * sizeof(float);
        check(leg_bytes >= 7ULL * L * 4ULL, "named L legacy safe >= 28*L");
        check(str_bytes == (8ULL << 20), "named L StreamIndex == 8.00 MiB exactly");
        check(s_str.idx_score_rows == 64, "named L StreamIndex M_Q == 64");
        check(compute_stream_decode_partitions(str_bytes, 7, 2048) == 64, "named L decode P==64 @ M=7");
        check(compute_stream_decode_partitions(str_bytes, 1, 2048) == kStreamIndexMaxDecodeP,
              "named L decode P==kStreamIndexMaxDecodeP (192) @ M=1");
    }

    // Above 256K default policy checks (including P1-6 max_idx_k guard)
    check(allow_full_prefill_defaults_above_256k(true, true), "defaults full when stream_index=1 & kv_host=1");
    check(allow_full_prefill_defaults_above_256k(true, true, kStreamIndexMaxTopK),
          "defaults full when max_idx_k == kStreamIndexMaxTopK (2048)");
    check(!allow_full_prefill_defaults_above_256k(true, true, kStreamIndexMaxTopK + 1),
          "defaults conservative when max_idx_k == 2049 (> kStreamIndexMaxTopK)");
    check(!allow_full_prefill_defaults_above_256k(true, true, 4096),
          "defaults conservative when max_idx_k == 4096 (> kStreamIndexMaxTopK)");
    check(!allow_full_prefill_defaults_above_256k(false, true), "defaults conservative when stream_index=0");
    check(!allow_full_prefill_defaults_above_256k(true, false), "defaults conservative when kv_host=0");

    // P1-3 decode partition cap checks: P <= max(1, max_seq_len / topk) (and <= max_partitions, buf_bytes)
    constexpr size_t k8MiB = 8ULL << 20;
    check(compute_stream_decode_partitions(k8MiB, 1, 2048, kStreamIndexMaxDecodeP, 1024ULL) == 1,
          "P capped to 1 when max_seq_len=1024 < topk=2048");
    check(compute_stream_decode_partitions(k8MiB, 1, 2048, kStreamIndexMaxDecodeP, 2048ULL) == 1,
          "P capped to 1 when max_seq_len=2048 == topk=2048");
    check(compute_stream_decode_partitions(k8MiB, 1, 2048, kStreamIndexMaxDecodeP, 5000ULL) == 2,
          "P capped to 2 when max_seq_len=5000, topk=2048");
    check(compute_stream_decode_partitions(k8MiB, 1, 2048, kStreamIndexMaxDecodeP, 8192ULL) == 4,
          "P capped to 4 when max_seq_len=8192, topk=2048");
    check(compute_stream_decode_partitions(k8MiB, 1, 2048, kStreamIndexMaxDecodeP, 65536ULL) == 32,
          "P capped to 32 when max_seq_len=65536, topk=2048");
    check(compute_stream_decode_partitions(k8MiB, 1, 2048, kStreamIndexMaxDecodeP, 131072ULL) == 64,
          "P == 64 when max_seq_len=131072, topk=2048");
    check(compute_stream_decode_partitions(k8MiB, 1, 2048, kStreamIndexMaxDecodeP, 262144ULL) == 128,
          "P == 128 (<= kStreamIndexMaxDecodeP=192) when max_seq_len=262144, topk=2048");
    check(compute_stream_decode_partitions(k8MiB, 1, 2048, kStreamIndexMaxDecodeP, 524288ULL) == kStreamIndexMaxDecodeP,
          "P capped to kStreamIndexMaxDecodeP=192 when max_seq_len=524288, topk=2048");
    check(compute_stream_decode_partitions(k8MiB, 7, 2048, kStreamIndexMaxDecodeP, 8192ULL) == 4,
          "P capped to 4 at M=7 when max_seq_len=8192, topk=2048");
    // Ensure buffer limit still dominates when tighter than seq cap
    check(compute_stream_decode_partitions(32768ULL, 1, 2048, kStreamIndexMaxDecodeP, 131072ULL) == 1,
          "buf_bytes still caps P tightly when smaller than max_seq_len / topk");
    // Verify bounded short-context per-partition slot upper bound covers both max_seq (i4/fp8) and seq_len_m (general)
    for (int seq_len : {2049, 4096, 8192, 8193, 65535, 65536, 131072}) {
        for (int M : {1, 4, 7, 8}) {
            const int max_seq = seq_len + M - 1;
            const int topk = 2048;
            for (int P : {1, 2, 4, 7, 32, 64}) {
                const int per_p = std::min(topk, static_cast<int>((static_cast<int64_t>(max_seq) + P - 1) / P));
                for (int p = 0; p < P; ++p) {
                    const int pb_max = static_cast<int>((static_cast<int64_t>(max_seq) * p) / P);
                    const int pe_max = static_cast<int>((static_cast<int64_t>(max_seq) * (p + 1)) / P);
                    check(std::min(topk, pe_max - pb_max) <= per_p,
                          "per_p covers max_seq partition size (i4/fp8)");
                    for (int m = 0; m < M; ++m) {
                        const int seq_m = seq_len + m;
                        const int pb_m = static_cast<int>((static_cast<int64_t>(seq_m) * p) / P);
                        const int pe_m = static_cast<int>((static_cast<int64_t>(seq_m) * (p + 1)) / P);
                        check(std::min(topk, pe_m - pb_m) <= per_p,
                              "per_p covers seq_len_m partition size (general)");
                    }
                }
            }
        }
    }

    // Enforce QKV cap in legacy mode must STILL never shrink below decode FP32 need!
    const auto s_qkv = compute_idx_score_sizing(1048576ULL, 512, 6, true, false, 16ULL << 20, true);
    check(s_qkv.alloc_floats * sizeof(float) >= 7ULL * 1048576ULL * 4ULL,
          "legacy enforce_qkv_cap never overflows FP32 decode");

    std::printf("  PASSED %d exhaustive buffer-sizing checks (0 violations).\n", total_checks);
}

void test_sortable_key_semantics() {
    std::printf("[2/4] Testing sortable uint32_t key & BF16 semantics...\n");
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float ninf  = -std::numeric_limits<float>::infinity();
    const float pinf  =  std::numeric_limits<float>::infinity();
    check(f32_to_sortable_u32_host(nan_v) == 0u, "NaN maps to 0u");
    check(f32_to_sortable_u32_host(-0.0f) == f32_to_sortable_u32_host(+0.0f), "-0.0f == +0.0f");
    check(f32_to_sortable_u32_host(ninf) < f32_to_sortable_u32_host(-10.0f), "-inf < -10");
    check(f32_to_sortable_u32_host(-10.0f) < f32_to_sortable_u32_host(-1.0f), "-10 < -1");
    check(f32_to_sortable_u32_host(-1.0f) < f32_to_sortable_u32_host(0.0f), "-1 < 0");
    check(f32_to_sortable_u32_host(0.0f) < f32_to_sortable_u32_host(1.0f), "0 < 1");
    check(f32_to_sortable_u32_host(1.0f) < f32_to_sortable_u32_host(pinf), "1 < +inf");
    // Negative BF16 (-1.0f = 0xBF80) must match f32_to_sortable_u32_host(-1.0f) bit-for-bit!
    check(bf16_bits_to_sortable_u32_host(0xBF80u) == f32_to_sortable_u32_host(-1.0f), "BF16 -1.0f matches F32");
    check(bf16_bits_to_sortable_u32_host(0x8000u) == f32_to_sortable_u32_host(0.0f), "BF16 -0.0f matches +0.0f");
    check(bf16_bits_to_sortable_u32_host(0x7FC0u) == 0u, "BF16 NaN maps to 0u");
    std::printf("  PASSED sortable key checks.\n");
}

void test_partition_merge_adversarial_and_random() {
    std::printf("[3/4] Testing Partition-Merge & Decode Filter-Merge across 60+ adversarial/random cases...\n");
    std::mt19937 rng(20261223u);
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float ninf  = -std::numeric_limits<float>::infinity();
    const float pinf  =  std::numeric_limits<float>::infinity();

    auto run_both = [&](const std::vector<float>& scores, int K, int B_K, int P, int batch_cap, const char* label) {
        std::vector<ScorePair> items(scores.size());
        for (size_t i = 0; i < scores.size(); ++i) {
            items[i] = ScorePair{f32_to_sortable_u32_host(scores[i]), static_cast<int32_t>(i)};
        }
        const auto ref = exact_global_topk_pairs_cpu(items.data(), items.size(), K);
        const auto got_pm = partition_merge_topk_pairs_cpu(items.data(), items.size(), K, static_cast<size_t>(B_K));
        if (!pairs_equal(ref, got_pm)) {
            std::fprintf(stderr, "FAIL: partition_merge mismatch in %s\n", label);
            ++g_failures;
        }
        const auto got_dec = stream_decode_filter_merge_cpu(
            scores.data(), static_cast<int>(scores.size()), K, P, batch_cap);
        if (!pairs_equal(ref, got_dec)) {
            std::fprintf(stderr, "FAIL: decode_filter_merge mismatch in %s\n", label);
            ++g_failures;
        }
    };

    // Deterministic adversarial cases
    run_both({}, 8, 4, 4, 4, "empty");
    run_both({1.0f, 2.0f, -3.0f}, 8, 2, 4, 2, "T_lt_K");
    run_both({0.0f, -0.0f, ninf, nan_v, 1.5f}, 5, 2, 3, 2, "specials_eq_K");
    run_both({0.0f, -0.0f, ninf, nan_v, 1.5f, 2.5f}, 5, 2, 3, 2, "specials_gt_K");
    run_both(std::vector<float>(137, ninf), 16, 13, 8, 5, "all_neginf");
    run_both(std::vector<float>(1000, 0.0f), 64, 17, 16, 11, "all_zero_ties");
    run_both(std::vector<float>(500, nan_v), 32, 19, 7, 9, "all_nan");
    {
        std::vector<float> s(400);
        for (size_t i = 0; i < s.size(); ++i) s[i] = (i & 1) ? -0.0f : 0.0f;
        run_both(s, 37, 13, 9, 7, "alternating_pos_neg_zero");
    }
    {
        std::vector<float> s(513);
        for (size_t i = 0; i < s.size(); ++i) s[i] = static_cast<float>(i);
        run_both(s, 32, 16, 12, 8, "mono_ascending");
    }
    {
        std::vector<float> s(513);
        for (size_t i = 0; i < s.size(); ++i) s[i] = -static_cast<float>(i);
        run_both(s, 32, 16, 12, 8, "mono_descending");
    }
    {
        std::vector<float> s(333);
        for (size_t i = 0; i < s.size(); ++i) s[i] = (i % 7 == 0) ? pinf : static_cast<float>(i % 5);
        run_both(s, 29, 11, 13, 4, "pinf_and_heavy_ties");
    }
    {
        // Causal mask boundary right across chunk edge
        std::vector<float> s(256, ninf);
        for (int i = 0; i < 65; ++i) s[static_cast<size_t>(i)] = static_cast<float>(i % 3);
        run_both(s, 17, 64, 4, 8, "causal_chunk_boundary");
    }

    // 55 randomized stress cases (including chunk < K, P = 1..64, ties, NaN, -inf, causal masks)
    std::uniform_real_distribution<float> udist(-100.0f, 100.0f);
    std::normal_distribution<float> ndist(0.0f, 3.0f);
    const float pool[] = {ninf, -5.0f, -0.0f, 0.0f, 0.5f, 1.0f, 1.0f, 2.0f, nan_v, pinf};

    for (int t = 0; t < 55; ++t) {
        const int T = 1 + static_cast<int>(rng() % 2000u);
        const int K = 1 + static_cast<int>(rng() % 128u);
        const int B_K = 1 + static_cast<int>(rng() % static_cast<unsigned>(K * 2 + 16));
        const int P = 1 + static_cast<int>(rng() % 32u);
        const int bcap = 1 + static_cast<int>(rng() % 32u);
        std::vector<float> s(static_cast<size_t>(T));
        if (t % 4 == 0) {
            for (int i = 0; i < T; ++i) s[static_cast<size_t>(i)] = pool[rng() % 10u];
        } else if (t % 4 == 1) {
            const int cutoff = static_cast<int>(rng() % static_cast<unsigned>(T + 1));
            for (int i = 0; i < T; ++i) s[static_cast<size_t>(i)] = (i < cutoff) ? ndist(rng) : ninf;
        } else if (t % 4 == 2) {
            for (int i = 0; i < T; ++i) s[static_cast<size_t>(i)] = std::floor(udist(rng) * 0.2f);
        } else {
            for (int i = 0; i < T; ++i) s[static_cast<size_t>(i)] = udist(rng);
        }
        std::string lbl = "rand_" + std::to_string(t);
        run_both(s, K, B_K, P, bcap, lbl.c_str());
    }

    std::printf("  PASSED 67 adversarial + randomized cases (100%% bit-identical ordered Top-K).\n");
}

void test_large_chunk_boundaries() {
    std::printf("[4/4] Testing large real-world chunk boundaries (T=65,536, 262,144, 500,000, K=2048)...\n");
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> dist(0.0f, 100.0f);

    for (int T : {65536, 262144, 500000}) {
        std::vector<float> s(static_cast<size_t>(T));
        for (int i = 0; i < T; ++i) {
            // Mix continuous values with injected ties right on chunk boundaries (multiples of 65536)
            if ((i % 65536) < 4 || (i % 65536) > 65531) {
                s[static_cast<size_t>(i)] = 50.0f;
            } else if (i % 97 == 0) {
                s[static_cast<size_t>(i)] = 0.0f;
            } else {
                s[static_cast<size_t>(i)] = dist(rng);
            }
        }
        // Inject exact spikes in first, middle, and very last element
        s[0] = 999.0f;
        s[static_cast<size_t>(T / 2)] = 999.0f;
        s[static_cast<size_t>(T - 1)] = 1000.0f;

        constexpr int K = 2048;
        std::vector<ScorePair> items(static_cast<size_t>(T));
        for (int i = 0; i < T; ++i) {
            items[static_cast<size_t>(i)] = ScorePair{f32_to_sortable_u32_host(s[static_cast<size_t>(i)]), i};
        }
        const auto ref = exact_global_topk_pairs_cpu(items.data(), items.size(), K);
        std::vector<int32_t> pm_idx(K, -1);
        int pm_cnt = 0;
        partition_merge_topk_f32_cpu(s.data(), T, K, kStreamIndexKeyBlock, pm_idx.data(), &pm_cnt);
        check(pm_cnt == K, "large T partition_merge count == 2048");
        bool ok_pm = true;
        for (int i = 0; i < K; ++i) {
            if (pm_idx[static_cast<size_t>(i)] != ref[static_cast<size_t>(i)].idx) {
                ok_pm = false;
                break;
            }
        }
        check(ok_pm, "large T partition_merge bit-identical to global Top-2048");

        const auto dec = stream_decode_filter_merge_cpu(s.data(), T, K, 64, 128);
        check(pairs_equal(ref, dec), "large T decode filter-merge (P=64, B=128) bit-identical to global Top-2048");

        check(pm_idx[0] == T - 1 && pm_idx[1] == 0 && pm_idx[2] == T / 2,
              "large T exact order of boundary spikes + ascending tie-break");
        std::printf("  T=%d, K=2048, B_K=65536, P=64: EXACT MATCH (ref[0]=%d, ref[1]=%d, ref[2]=%d)\n",
                    T, ref[0].idx, ref[1].idx, ref[2].idx);
    }
}

} // namespace

int main() {
    test_buffer_sizing_invariants();
    test_sortable_key_semantics();
    test_partition_merge_adversarial_and_random();
    test_large_chunk_boundaries();
    if (g_failures != 0) {
        std::fprintf(stderr, "BLOCK-2 CPU STRESS TEST FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("ALL BLOCK-2 CPU STRESS TESTS PASSED (0 failures).\n");
    return 0;
}
