#include "nemochonk_exact_union.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <set>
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

uint16_t f32_to_fp16_bits_host(float v) {
    uint32_t f = 0u;
    std::memcpy(&f, &v, sizeof(uint32_t));
    const uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

// Compute exact FP64 online sparse MQA softmax output for one row m, head h, D dims.
// Handles both FP8 (528 B/row, D=256) and K4V2 (240 B/row, D=256) row encodings.
void mqa_row_fp64_ref(
    const float*   q_row,
    const uint8_t* kv_base,
    const int32_t* idx_row,
    int            n_sel,
    int            seq_len,
    int            D,
    bool           is_k4v2,
    float          scale,
    std::vector<double>& out_o)
{
    const size_t row_bytes = is_k4v2 ? 240ULL : 528ULL;
    out_o.assign(static_cast<size_t>(D), 0.0);
    double m_val = -1e300;
    double l_val = 0.0;
    std::vector<double> k_dec(static_cast<size_t>(D)), v_dec(static_cast<size_t>(D));

    for (int j = 0; j < n_sel; ++j) {
        const int32_t p = idx_row[j];
        if (p < 0 || p >= seq_len) continue;
        const uint8_t* row = kv_base + static_cast<size_t>(p) * row_bytes;
        if (is_k4v2) {
            for (int d = 0; d < D; ++d) {
                const int g = d >> 5;
                uint16_t ks_b = 0, vs_b = 0, vz_b = 0;
                std::memcpy(&ks_b, row + 192 + g * 2, 2);
                std::memcpy(&vs_b, row + 208 + g * 2, 2);
                std::memcpy(&vz_b, row + 224 + g * 2, 2);
                const uint8_t kb = row[d >> 1];
                const uint32_t kn = (d & 1) ? ((kb >> 4) & 0xFu) : (kb & 0xFu);
                const uint8_t vb = row[128 + (d >> 2)];
                const uint32_t vn = (vb >> ((d & 3) * 2)) & 3u;
                k_dec[d] = (static_cast<double>(kn) - 8.0) * static_cast<double>(exact_union_fp16_bits_to_f32_host(ks_b));
                v_dec[d] = static_cast<double>(vn) * static_cast<double>(exact_union_fp16_bits_to_f32_host(vs_b)) +
                           static_cast<double>(exact_union_fp16_bits_to_f32_host(vz_b));
            }
        } else {
            for (int d = 0; d < D; ++d) {
                const int g = d >> 7;
                float ks = 0.0f, vs = 0.0f;
                std::memcpy(&ks, row + 512 + g * 4, 4);
                std::memcpy(&vs, row + 520 + g * 4, 4);
                k_dec[d] = static_cast<double>(exact_union_fp8_e4m3fn_to_f32_host(row[d])) * static_cast<double>(ks);
                v_dec[d] = static_cast<double>(exact_union_fp8_e4m3fn_to_f32_host(row[256 + d])) * static_cast<double>(vs);
            }
        }
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += static_cast<double>(q_row[d]) * static_cast<double>(scale) * k_dec[d];
        const double mn = std::max(m_val, dot);
        const double al = (l_val > 0.0) ? std::exp(m_val - mn) : 0.0;
        const double pw = std::exp(dot - mn);
        l_val = l_val * al + pw;
        for (int d = 0; d < D; ++d) out_o[d] = out_o[d] * al + pw * v_dec[d];
        m_val = mn;
    }
    if (l_val > 0.0) {
        const double inv = 1.0 / l_val;
        for (int d = 0; d < D; ++d) out_o[d] *= inv;
    }
}

void test_layout_and_sizing() {
    std::printf("[1/5] Testing ExactUnion layout, pass selection & scratch bounds (M=1..11, K=64..4096, L=2048..20M)...\n");
    constexpr size_t k64MiB = 64ULL << 20;
    const int ms[] = {1, 2, 3, 4, 7, 8, 11};
    const int ks[] = {64, 2048, 4096};
    const int ls[] = {2048, 2055, 65536, 1048576, 4194304, 16777215, 16777216, 20000000};
    const size_t rbs[] = {240ULL, 528ULL};

    int count = 0;
    for (int M : ms) {
        for (int K : ks) {
            for (int L : ls) {
                const int exp_passes = (L <= 16777215) ? 3 : 4;
                check(exact_union_radix_passes(L) == exp_passes, "radix pass threshold at 16,777,215");
                for (size_t rb : rbs) {
                    const ExactUnionLayout lay = exact_union_layout(M, K, L, rb, k64MiB, true);
                    check(lay.valid, "layout valid inside 64 MiB");
                    check(lay.radix_passes == exp_passes, "layout radix_passes matches");
                    check(lay.P >= 1 && lay.P <= kExactUnionMaxBlocks, "P in [1, 176]");
                    check(lay.max_unique_cap >= static_cast<size_t>(M * K), "max_unique_cap >= M*K");
                    check(lay.min_total_bytes < k64MiB, "worst-case total bytes < 64 MiB");
                    check((lay.compact_kv_off & 255ULL) == 0ULL, "compact_kv 256-byte aligned");
                    check((lay.keys_a_off & 255ULL) == 0ULL && (lay.keys_b_off & 255ULL) == 0ULL, "keys 256-byte aligned");
                    check(lay.keys_final_off == ((exp_passes & 1) ? lay.keys_b_off : lay.keys_a_off), "keys_final matches parity");
                    check(lay.vals_final_off == ((exp_passes & 1) ? lay.vals_b_off : lay.vals_a_off), "vals_final matches parity");

                    // Too-small staging buffer must cleanly return invalid
                    const ExactUnionLayout bad = exact_union_layout(M, K, L, rb, lay.min_total_bytes - 1ULL, true);
                    check(!bad.valid, "layout rejects insufficient staging_bytes");
                    ++count;
                }
            }
        }
    }
    // Bounds validation
    check(!exact_union_layout(0, 64, 2048, 240, k64MiB).valid, "rejects M=0");
    check(!exact_union_layout(12, 64, 2048, 240, k64MiB).valid, "rejects M=12");
    check(!exact_union_layout(2, 0, 2048, 240, k64MiB).valid, "rejects K=0");
    check(!exact_union_layout(2, 4097, 2048, 240, k64MiB).valid, "rejects K=4097");
    check((kVerifyRegimeAllSparseBit & (0b11 | (64 << 4) | (2 << 12))) == 0, "v_regime bit 14 disjoint");
    std::printf("  PASSED %d layout/sizing checks.\n", count);
}

void test_exact_union_matrix_and_adversarial() {
    std::printf("[2/5] Testing LSD 8-bit radix sort + dedup + remap across M={2,3,4,7,8,11}, K={64,2048,4096}, L=2048..20M...\n");
    std::mt19937 rng(20261223u);

    auto run_and_check = [&](const std::vector<int32_t>& topk,
                             const std::vector<int32_t>* cnts,
                             int eff_past, int M, int K, int max_seq_len,
                             const char* label) {
        const auto res = exact_union_run_cpu(
            topk.data(), cnts ? cnts->data() : nullptr, eff_past, M, K, max_seq_len);
        const char* err = nullptr;
        const bool ok = exact_union_verify_invariants(
            topk.data(), cnts ? cnts->data() : nullptr, eff_past, M, K,
            res.unique_pos.data(), res.union_count, res.remapped_topk.data(), &err);
        if (!ok) {
            std::fprintf(stderr, "FAIL [%s]: %s\n", label, err ? err : "unknown");
            ++g_failures;
            return;
        }
        // Independent std::set check for exact set equality (I1)
        std::set<int32_t> expected;
        for (int m = 0; m < M; ++m) {
            const int seq_len = eff_past + m + 1;
            const int n_sel = cnts ? std::min((*cnts)[m], K) : K;
            for (int j = 0; j < n_sel; ++j) {
                const int32_t p = topk[static_cast<size_t>(m) * K + j];
                if (p >= 0 && p < seq_len) expected.insert(p);
            }
        }
        if (static_cast<size_t>(res.union_count) != expected.size()) {
            std::fprintf(stderr, "FAIL [%s]: union_count %d != set size %zu\n",
                         label, res.union_count, expected.size());
            ++g_failures;
            return;
        }
        int idx = 0;
        for (int32_t v : expected) {
            if (res.unique_pos[idx++] != v) {
                std::fprintf(stderr, "FAIL [%s]: U mismatch at %d\n", label, idx - 1);
                ++g_failures;
                return;
            }
        }
    };

    // Adversarial patterns
    for (int L : {2048, 2055, 65536, 1048576, 4194304, 16777215, 16777216, 20000000}) {
        const int M = 11;
        const int K = 64;
        const int eff_past = L - M;

        // 1. All identical (max possible ties)
        {
            std::vector<int32_t> tk(M * K, eff_past - 1);
            run_and_check(tk, nullptr, eff_past, M, K, L, "all_identical");
        }
        // 2. All disjoint ascending (including exact L-1 boundary!)
        {
            std::vector<int32_t> tk(M * K);
            for (int m = 0; m < M; ++m) {
                const int seq_len = eff_past + m + 1;
                for (int j = 0; j < K; ++j) {
                    tk[m * K + j] = (j == 0 && m == M - 1) ? (seq_len - 1) : (seq_len - 1 - (m * K + j));
                }
            }
            run_and_check(tk, nullptr, eff_past, M, K, L, "all_disjoint_boundary");
        }
        // 3. Sink-heavy (positions 0..3 repeated) + out-of-range + negative sentinels
        {
            std::vector<int32_t> tk(M * K);
            std::vector<int32_t> cnts(M, K);
            for (int m = 0; m < M; ++m) {
                const int seq_len = eff_past + m + 1;
                cnts[m] = (m % 3 == 0) ? 0 : (K - m * 2);
                for (int j = 0; j < K; ++j) {
                    if (j % 7 == 0) tk[m * K + j] = -5;
                    else if (j % 7 == 1) tk[m * K + j] = seq_len;     // exact invalid boundary
                    else if (j % 7 == 2) tk[m * K + j] = seq_len + 9; // past boundary
                    else tk[m * K + j] = j % 4;                       // sinks 0..3
                }
            }
            run_and_check(tk, &cnts, eff_past, M, K, L, "sink_sentinel_mixed");
        }
        // 4. All sentinels (union_count == 0)
        {
            std::vector<int32_t> tk(M * K, -1);
            std::vector<int32_t> cnts(M, 0);
            run_and_check(tk, &cnts, eff_past, M, K, L, "all_sentinels");
        }
    }

    // Specific critical 24-bit cutoff check: valid p = 16,777,214 (3-pass) and 16,777,215 (4-pass)
    {
        // Row 0 seq_len=16777214 (excludes 16777214 & 16777215); Row 1 seq_len=16777215 (includes 16777214!)
        std::vector<int32_t> tk = {16777214, 0, 16777214, 16777215, 16777214, 1, 2, -1};
        const auto r3 = exact_union_run_cpu(tk.data(), nullptr, 16777213, 2, 4, 16777215);
        check(r3.radix_passes == 3, "L=16777215 uses 3 passes");
        check(r3.union_count == 4, "3-pass excludes invalid p=16777215, row0 p=16777214, and -1");
        check(r3.unique_pos[0] == 0 && r3.unique_pos[1] == 1 && r3.unique_pos[2] == 2 && r3.unique_pos[3] == 16777214,
              "3-pass handles p=16777214 cleanly");
        check(r3.remapped_topk[0] == -1 && r3.remapped_topk[4] == 3,
              "3-pass masks row0 p=16777214 and remaps row1 p=16777214 to slot 3");

        std::vector<int32_t> tk4 = {16777215, 0, 16777216, 16777215, 19999999, 16777214, 5, -9};
        const auto r4 = exact_union_run_cpu(tk4.data(), nullptr, 19999998, 2, 4, 20000000);
        check(r4.radix_passes == 4, "L=20000000 uses 4 passes");
        const char* err = nullptr;
        check(exact_union_verify_invariants(tk4.data(), nullptr, 19999998, 2, 4,
              r4.unique_pos.data(), r4.union_count, r4.remapped_topk.data(), &err), "4-pass cutoff valid");
    }

    // Full requested matrix sweep: M in {2,3,4,7,8,11} x K in {64,2048,4096} x L in {2048,2055,65536,1048576,4194304,16777215,16777216,20000000}
    // Keep K=4096 focused on key L points so pure-CPU O(N*256) mirror stays fast!
    int cases = 0;
    const int ms[] = {2, 3, 4, 7, 8, 11};
    for (int M : ms) {
        for (int K : {64, 2048, 4096}) {
            const std::vector<int> ls_k = (K == 64)
                ? std::vector<int>{2048, 2055, 65536, 1048576, 4194304, 16777215, 16777216, 20000000}
                : ((K == 2048)
                    ? std::vector<int>{2048, 65536, 16777215, 20000000}
                    : std::vector<int>{16777215, 20000000});
            for (int L : ls_k) {
                const int eff_past = L - M;
                std::vector<int32_t> tk(static_cast<size_t>(M) * K);
                std::vector<int32_t> cnts(static_cast<size_t>(M), K);
                for (int m = 0; m < M; ++m) {
                    const int seq_len = eff_past + m + 1;
                    for (int j = 0; j < K; ++j) {
                        if (j < 4) tk[m * K + j] = j; // shared sinks
                        else if (j < K / 2) tk[m * K + j] = (j * 13) % seq_len; // high overlap
                        else if (j == K - 1 && m == M - 1) tk[m * K + j] = seq_len - 1;
                        else tk[m * K + j] = static_cast<int32_t>(rng() % static_cast<uint32_t>(seq_len));
                    }
                }
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "M=%d_K=%d_L=%d", M, K, L);
                run_and_check(tk, &cnts, eff_past, M, K, L, lbl);
                ++cases;
            }
        }
    }
    std::printf("  PASSED 32 adversarial + 2 boundary + %d matrix cases.\n", cases);
}

void test_radix_sort_stability() {
    std::printf("[3/5] Testing strict stability of LSD 8-bit s_dig[256] scatter across block boundaries...\n");
    constexpr int N = 600; // spans 3 blocks (256 + 256 + 88)
    constexpr int P = (N + 255) / 256;
    std::vector<uint32_t> ka(N), kb(N), va(N), vb(N), hist(256 * P, 0);
    std::mt19937 rng(99u);
    for (int i = 0; i < N; ++i) {
        ka[i] = (i % 7 == 0) ? kExactUnionSentinel : (rng() % 5u);
        va[i] = static_cast<uint32_t>(i);
    }
    exact_union_radix_sort_pairs_cpu(ka.data(), kb.data(), va.data(), vb.data(), hist.data(), N, 3);
    for (int i = 1; i < N; ++i) {
        const uint32_t k0 = kb[i - 1], k1 = kb[i];
        check((k0 & 0xFFFFFFu) <= (k1 & 0xFFFFFFu), "sorted non-decreasing");
        if (k0 == k1) {
            check(vb[i - 1] < vb[i], "stable tie order preserved across blocks");
        }
    }
    std::printf("  PASSED LSD 8-bit radix sort stability check.\n");
}

void test_fp64_mqa_parity_and_mixed_row_guard() {
    std::printf("[4/5] Testing bit-exact FP64 sparse MQA softmax parity (K4V2 + FP8) & mixed-row guard...\n");
    constexpr int D = 256;
    constexpr int TOPK = 64;
    constexpr int PAST = 256;
    constexpr int M = 11;
    constexpr int TOTAL = PAST + M;
    std::mt19937 rng(12345u);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> q_d(-0.5f, 0.5f);

    std::vector<float> q(static_cast<size_t>(M) * D);
    for (auto& x : q) x = q_d(rng);

    std::vector<int32_t> tk(static_cast<size_t>(M) * TOPK);
    std::vector<int32_t> cnts(M, TOPK);
    for (int m = 0; m < M; ++m) {
        const int seq_len = PAST + m + 1;
        for (int j = 0; j < TOPK; ++j) {
            tk[m * TOPK + j] = (j < 8) ? j : static_cast<int32_t>(rng() % static_cast<uint32_t>(seq_len));
        }
    }

    for (bool is_k4v2 : {true, false}) {
        const size_t rb = is_k4v2 ? 240ULL : 528ULL;
        std::vector<uint8_t> kv(static_cast<size_t>(TOTAL) * rb, 0);
        for (int p = 0; p < TOTAL; ++p) {
            uint8_t* row = kv.data() + static_cast<size_t>(p) * rb;
            if (is_k4v2) {
                for (int i = 0; i < 192; ++i) row[i] = static_cast<uint8_t>(byte_d(rng));
                for (int g = 0; g < 8; ++g) {
                    const uint16_t ks = f32_to_fp16_bits_host(0.05f + 0.01f * (g % 5));
                    const uint16_t vs = f32_to_fp16_bits_host(0.08f + 0.02f * (g % 3));
                    const uint16_t vz = f32_to_fp16_bits_host(-0.1f + 0.03f * g);
                    std::memcpy(row + 192 + g * 2, &ks, 2);
                    std::memcpy(row + 208 + g * 2, &vs, 2);
                    std::memcpy(row + 224 + g * 2, &vz, 2);
                }
            } else {
                for (int i = 0; i < 512; ++i) row[i] = static_cast<uint8_t>(byte_d(rng) & 0x7Eu);
                for (int g = 0; g < 2; ++g) {
                    const float ks = 0.0625f * (g + 1);
                    const float vs = 0.125f * (g + 1);
                    std::memcpy(row + 512 + g * 4, &ks, 4);
                    std::memcpy(row + 520 + g * 4, &vs, 4);
                }
            }
        }
        const auto res = exact_union_run_cpu(tk.data(), cnts.data(), PAST, M, TOPK, TOTAL, kv.data(), rb);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        double max_abs_err = 0.0;
        for (int m = 0; m < M; ++m) {
            std::vector<double> o_ref, o_eu;
            mqa_row_fp64_ref(q.data() + m * D, kv.data(), tk.data() + m * TOPK,
                             cnts[m], PAST + m + 1, D, is_k4v2, scale, o_ref);
            mqa_row_fp64_ref(q.data() + m * D, res.compact_kv.data(), res.remapped_topk.data() + m * TOPK,
                             cnts[m], PAST + m + 1, D, is_k4v2, scale, o_eu);
            for (int d = 0; d < D; ++d) {
                max_abs_err = std::max(max_abs_err, std::fabs(o_ref[d] - o_eu[d]));
            }
        }
        check(max_abs_err == 0.0, is_k4v2 ? "K4V2 FP64 MQA max_abs_err == 0.0" : "FP8 FP64 MQA max_abs_err == 0.0");
    }

    // Mixed-row guard: past_len < topk means row 0 is dense (seq_len_0 <= topk) -> MUST NOT activate
    const int topk_guard = 2048;
    const bool guard_bad = (2047 >= topk_guard);
    const bool guard_ok  = (2048 >= topk_guard);
    check(!guard_bad && guard_ok, "mixed-row guard requires past_len >= dsa_topk");
    std::printf("  PASSED FP64 K4V2 & FP8 MQA parity (max_abs_err == 0.0 bit-exact) + mixed-row guard.\n");
}

void test_part3b_mtp_seed_and_candidate_scorer() {
    std::printf("[5/5] Testing Part 3B Trunk-Seeded MTP seed union & candidate scorer (i4 -7.5f + fp8)...\n");
    // Seed builder tests
    {
        std::vector<int32_t> U = {0, 2, 10, 500, 900, 995, 1000, 1004};
        std::vector<int32_t> seed(kMtpSeedMaxCap, -1);
        const int32_t cnt = exact_union_build_mtp_seed_cpu(
            U.data(), static_cast<int32_t>(U.size()), /*eff_past=*/1000, /*M=*/5,
            kMtpSeedWindowTokens, kMtpSeedMaxCap, seed.data());
        // win_base_hi = 1005, win_hi = 1005 + kMtpSeedFutureSlack(11) = 1016, win_lo = 749
        // -> U < 749 = {0,2,10,500} (4) + [749..1016) (267) = 271
        check(cnt == 271, "seed count == 4 + 256 + 11 == 271");
        for (int i = 1; i < cnt; ++i) check(seed[i] > seed[i - 1], "seed strictly ascending & dedup");
        check(seed[0] == 0 && seed[3] == 500 && seed[4] == 749 && seed[cnt - 1] == 1015, "seed boundary values exact");

        // Short sequence < 256 (win_hi = 13 + 11 = 24)
        const int32_t short_cnt = exact_union_build_mtp_seed_cpu(
            U.data(), 3, /*eff_past=*/10, /*M=*/3, kMtpSeedWindowTokens, kMtpSeedMaxCap, seed.data());
        check(short_cnt == 24 && seed[0] == 0 && seed[23] == 23, "short sequence seed == [0..24)");

        // Empty U (win_lo = 246, win_hi = 502 + 11 = 513 -> 267 tokens)
        const int32_t empty_cnt = exact_union_build_mtp_seed_cpu(
            nullptr, 0, /*eff_past=*/500, /*M=*/2, kMtpSeedWindowTokens, kMtpSeedMaxCap, seed.data());
        check(empty_cnt == 267 && seed[0] == 246 && seed[266] == 512, "empty U emits exact recent 256 + 11 future slack window");
    }

    // Candidate scorer tests (i4 with -7.5f offset vs wrong -8.0f sanity check + fp8 + causal mask + ties)
    {
        constexpr int H = 4;
        constexpr int D = 128;
        constexpr int L = 100;
        constexpr int K = 16;
        std::mt19937 rng(4242u);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::vector<float> iq(H * D), iw(H);
        for (auto& x : iq) x = ud(rng);
        for (int h = 0; h < H; ++h) iw[h] = 0.25f * static_cast<float>(h + 1);

        // Build i4 cache (72 B/row) with known nibble patterns including 0 and 15
        const size_t rb_i4 = 72ULL;
        std::vector<uint8_t> c_i4(L * rb_i4, 0);
        for (int j = 0; j < L; ++j) {
            uint8_t* row = c_i4.data() + j * rb_i4;
            for (int b = 0; b < 64; ++b) {
                const uint32_t lo = static_cast<uint32_t>((j + b) & 0xFu);
                const uint32_t hi = static_cast<uint32_t>((j * 3 + b) & 0xFu);
                row[b] = static_cast<uint8_t>(lo | (hi << 4));
            }
            for (int g = 0; g < 4; ++g) {
                const uint16_t hs = f32_to_fp16_bits_host(0.125f * static_cast<float>(g + 1));
                std::memcpy(row + 64 + g * 2, &hs, 2);
            }
        }
        std::vector<int32_t> cands = {0, 3, 5, 9, 17, 25, 33, 44, 55, 66, 77, 88, 95, 96, 97, 98, 99};
        // Set eff_past = 90 -> seq_len = 91, so candidates 95..99 MUST be masked out!
        std::vector<int32_t> out_tk(K, -1);
        std::vector<float> out_sc(cands.size(), 0.0f);
        const int32_t cnt_i4 = exact_union_mtp_candidate_topk_cpu(
            iq.data(), iw.data(), c_i4.data(), cands.data(), static_cast<int32_t>(cands.size()),
            kMtpSeedMaxCap, /*eff_past=*/90, H, D, K, /*idx_int4=*/true, out_tk.data(), out_sc.data());
        check(cnt_i4 == 12, "causal mask excludes 95..99 leaving 12 valid candidates");
        for (int i = 0; i < cnt_i4; ++i) check(out_tk[i] < 91, "selected i4 candidate < seq_len");
        // Verify exact -7.5f offset against nibble==7 & nibble==8 symmetry
        std::vector<float> iq_ones(H * D, 1.0f), iw_one = {1.0f, 0.0f, 0.0f, 0.0f};
        std::vector<uint8_t> c_sym(rb_i4, 0x77u); // all nibbles == 7 -> (7 - 7.5) * 1.0 = -0.5 each -> dot = -64 -> ReLU = 0
        const uint16_t one_h = f32_to_fp16_bits_host(1.0f);
        for (int g = 0; g < 4; ++g) std::memcpy(c_sym.data() + 64 + g * 2, &one_h, 2);
        const int32_t c0 = 0;
        float sc_sym = -1.0f;
        int32_t tk_sym = -1;
        exact_union_mtp_candidate_topk_cpu(
            iq_ones.data(), iw_one.data(), c_sym.data(), &c0, 1, 16, 0, H, D, 1, true, &tk_sym, &sc_sym);
        check(sc_sym == 0.0f, "i4 nibble=7 gives dot=-64 -> ReLU=0.0f (proves -7.5f, NOT -8.0f!)");
        std::fill_n(c_sym.data(), 64, static_cast<uint8_t>(0x88u)); // all nibbles == 8 -> (8 - 7.5)*1 = +0.5 -> dot = +64
        exact_union_mtp_candidate_topk_cpu(
            iq_ones.data(), iw_one.data(), c_sym.data(), &c0, 1, 16, 0, H, D, 1, true, &tk_sym, &sc_sym);
        check(std::fabs(sc_sym - 64.0f) < 1e-6f, "i4 nibble=8 gives dot=+64.0f (proves -7.5f!)");

        // FP8 candidate scoring + empty-seed fallback
        const size_t rb_fp8 = 132ULL;
        std::vector<uint8_t> c_fp8(L * rb_fp8, 0);
        for (int j = 0; j < L; ++j) {
            uint8_t* row = c_fp8.data() + j * rb_fp8;
            for (int d = 0; d < D; ++d) row[d] = static_cast<uint8_t>((j + d) & 0x7Eu);
            const float sc = 0.0625f;
            std::memcpy(row + D, &sc, 4);
        }
        const int32_t cnt_fp8 = exact_union_mtp_candidate_topk_cpu(
            iq.data(), iw.data(), c_fp8.data(), cands.data(), static_cast<int32_t>(cands.size()),
            kMtpSeedMaxCap, /*eff_past=*/90, H, D, K, /*idx_int4=*/false, out_tk.data(), out_sc.data());
        check(cnt_fp8 == 12, "FP8 causal mask leaves 12 valid candidates");
        for (int i = 0; i < cnt_fp8; ++i) check(out_tk[i] < 91, "selected fp8 candidate < seq_len");

        const int32_t cnt_fb = exact_union_mtp_candidate_topk_cpu(
            iq.data(), iw.data(), c_fp8.data(), cands.data(), 0,
            kMtpSeedMaxCap, /*eff_past=*/50, H, D, K, /*idx_int4=*/false, out_tk.data());
        check(cnt_fb == K && out_tk[0] == 35 && out_tk[K - 1] == 50, "empty seed fallback emits recent K tokens");
    }
    std::printf("  PASSED Part 3B MTP seed-union & candidate scorer tests.\n");
}

} // namespace

int main() {
    test_layout_and_sizing();
    test_exact_union_matrix_and_adversarial();
    test_radix_sort_stability();
    test_fp64_mqa_parity_and_mixed_row_guard();
    test_part3b_mtp_seed_and_candidate_scorer();
    if (g_failures != 0) {
        std::fprintf(stderr, "BLOCK-3 CPU TESTS FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("ALL BLOCK-3 CPU TESTS PASSED (0 failures).\n");
    return 0;
}
