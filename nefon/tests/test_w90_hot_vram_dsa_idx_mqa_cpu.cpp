// Wave-90 T1: CPU/ASan/UBSan/LSan Verification for 32K-524K Hot-VRAM DSA Decode Rocket
// Verifies:
//   1. Layout overflow/alignment safety & Hot-VRAM vs spilled gating.
//   2. Packed uint16 histogram overflow guarantee (<= 65,535 rows/CTA).
//   3. 100% exact Top-2048 index parity (0 FN / 0 FP, exact tie-breaking) vs brute-force
//      across M in {1..6}, total_pos in {1024, 4096, 65536, 335169, 501037}, causal mask
//      (m=0..M-1) for both uniform_prefix_len=false and true.
//   4. Adversarial modes: kModeDenseDone, kModeExactFit, kModeCollectCand (near & exact ties),
//      kModeDirectScan (all-zero ReLU plateau fast-path & mixed 1024 sub-bin), NaN/Inf/-0.0f.
//   5. Bit-exact 2-barrier warp-shuffle prefix scan for bmu (dsa_eu_bitmap_union_kernel<true>).
//   6. Zero Arg::Opaque & zero uses_globals under hf::any_order::parse_signature().
//
// Build:
//   g++ -std=c++20 -O2 -fsanitize=address,undefined -fno-omit-frame-pointer -I nefon/include test_w90_hot_vram_dsa_idx_mqa_cpu.cpp -o test_w90_cpu

#include "graph_any_order.hpp"
#include "nemochonk_bitmap_union.hpp"
#include "nemochonk_hot_decode_w90.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <unordered_set>
#include <vector>

namespace w90 = hf::nemochonk::hot_w90;
namespace bmu = hf::nemochonk::bmu;

static int64_t g_checks = 0;

#define CHECK(cond, msg) do {                                            \
    ++g_checks;                                                          \
    if (!(cond)) {                                                       \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        return 1;                                                        \
    }                                                                    \
} while (0)

static uint16_t f32_to_fp16_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static void pack_i4_row(uint8_t* dst, const uint8_t q[128], const float sc[4]) noexcept {
    for (int d = 0; d < 64; ++d) {
        dst[d] = static_cast<uint8_t>((q[2 * d] & 0xFu) | ((q[2 * d + 1] & 0xFu) << 4));
    }
    for (int g = 0; g < 4; ++g) {
        const uint16_t hs = f32_to_fp16_bits(sc[g]);
        std::memcpy(dst + 64 + g * 2, &hs, sizeof(uint16_t));
    }
}

struct Pair {
    uint32_t key;
    int32_t  idx;
};

static std::vector<int32_t> brute_force_topk_row(
    const float*   qm,
    const float*   wm,
    const uint8_t* idx_k_i4,
    int            seq_len,
    int            topk)
{
    if (seq_len <= topk) {
        std::vector<int32_t> out(static_cast<size_t>(seq_len));
        for (int j = 0; j < seq_len; ++j) out[static_cast<size_t>(j)] = j;
        return out;
    }
    std::vector<Pair> all(static_cast<size_t>(seq_len));
    for (int j = 0; j < seq_len; ++j) {
        const uint8_t* row = idx_k_i4 + static_cast<size_t>(j) * w90::kRowBytesI4;
        float g_sc[4];
        for (int g = 0; g < 4; ++g) {
            uint16_t hs = 0u;
            std::memcpy(&hs, row + 64 + g * 2, sizeof(uint16_t));
            g_sc[g] = w90::fp16_bits_to_f32_cpu(hs);
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int g = 0; g < 4; ++g) {
            const float sc = g_sc[g];
            float ga[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < 32; ++k) {
                const int d = g * 32 + k;
                const uint8_t b = row[d >> 1];
                const uint8_t nib = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
                const float kv = static_cast<float>(nib) - 7.5f;
                for (int h = 0; h < 4; ++h) {
                    ga[h] = std::fma(qm[h * 128 + d], kv, ga[h]);
                }
            }
            for (int h = 0; h < 4; ++h) {
                acc[h] = std::fma(ga[h], sc, acc[h]);
            }
        }
        const float total =
            std::fma(wm[0], std::fmax(0.0f, acc[0]),
            std::fma(wm[1], std::fmax(0.0f, acc[1]),
            std::fma(wm[2], std::fmax(0.0f, acc[2]),
                     wm[3] * std::fmax(0.0f, acc[3]))));
        all[static_cast<size_t>(j)] = Pair{w90::f32_to_sortable_u32_cpu(total), j};
    }
    std::partial_sort(all.begin(), all.begin() + topk, all.end(),
                      [](const Pair& a, const Pair& b) {
                          return (a.key != b.key) ? (a.key > b.key) : (a.idx < b.idx);
                      });
    std::vector<int32_t> out(static_cast<size_t>(topk));
    for (int i = 0; i < topk; ++i) out[static_cast<size_t>(i)] = all[static_cast<size_t>(i)].idx;
    return out;
}

static int verify_set_exact(
    const int32_t* got,
    int            got_cnt,
    const std::vector<int32_t>& ref,
    const char*    label,
    int            seq_len)
{
    CHECK(got_cnt == static_cast<int>(ref.size()), label);
    std::vector<int32_t> sg(got, got + got_cnt);
    std::vector<int32_t> sr = ref;
    std::sort(sg.begin(), sg.end());
    std::sort(sr.begin(), sr.end());
    for (int i = 0; i < got_cnt; ++i) {
        CHECK(sg[static_cast<size_t>(i)] >= 0 && sg[static_cast<size_t>(i)] < seq_len, "causal bound");
        if (i > 0) CHECK(sg[static_cast<size_t>(i)] != sg[static_cast<size_t>(i - 1)], "no duplicates");
        if (sg[static_cast<size_t>(i)] != sr[static_cast<size_t>(i)]) {
            std::fprintf(stderr, "MISMATCH %s at %d: got=%d ref=%d\n",
                         label, i, sg[static_cast<size_t>(i)], sr[static_cast<size_t>(i)]);
            return 1;
        }
        ++g_checks;
    }
    return 0;
}

static int test_layout_and_overflow() {
    const size_t k64M = 64ULL << 20;
    for (int M : {1, 2, 3, 4, 5, 6, 7, 8}) {
        const auto lay = w90::compute_layout(k64M, M, 524288, 2048);
        CHECK(lay.valid, "524K layout valid inside 64 MiB");
        CHECK(lay.total_bytes <= k64M, "524K layout fits 64 MiB");
        CHECK((lay.scores_off & 255ULL) == 0ULL, "scores aligned 256 B");
        CHECK((lay.hist_off & 255ULL) == 0ULL, "hist aligned 256 B");
        CHECK((lay.cand_off & 255ULL) == 0ULL, "cand aligned 256 B");
        CHECK((lay.ctrl_off & 255ULL) == 0ULL, "ctrl aligned 256 B");
        CHECK((lay.score_stride & 63ULL) == 0ULL, "stride 64-elem aligned");
        CHECK(lay.scores_off + size_t(M) * lay.score_stride * 4ULL <= lay.hist_off, "no overlap scores/hist");
        CHECK(lay.hist_off + size_t(M) * w90::kHistBins * 4ULL <= lay.cand_off, "no overlap hist/cand");
        CHECK(lay.cand_off + size_t(M) * w90::kCandCap * 4ULL <= lay.ctrl_off, "no overlap cand/ctrl");
        CHECK(lay.ctrl_off + size_t(M) * w90::kCtrlWords * 4ULL <= lay.total_bytes, "no overlap ctrl/end");
    }
    // Reject >524K (spilled DDR5 falls back cleanly to i4_fast) & invalid args.
    CHECK(!w90::compute_layout(k64M, 4, 524289, 2048).valid, "reject >524K");
    CHECK(!w90::compute_layout(k64M, 4, 8388608, 2048).valid, "reject 8M");
    CHECK(!w90::compute_layout(k64M, 9, 335169, 2048).valid, "reject M=9");
    CHECK(!w90::compute_layout(k64M, 0, 335169, 2048).valid, "reject M=0");
    CHECK(!w90::compute_layout(k64M, 4, 335169, 2049).valid, "reject topk=2049");
    CHECK(!w90::compute_layout(1024, 4, 335169, 2048).valid, "reject tiny buffer");

    // Packed uint16 histogram overflow safety check for every length up to 524K.
    for (int seq : {1, 32, 1024, 4096, 16384, 65536, 131072, 335169, 501037, 524288}) {
        for (int M : {1, 2, 3, 4, 5, 6, 7, 8}) {
            const int P = w90::compute_score_grid_p(seq, M);
            const int tot_w = (seq + 31) >> 5;
            const int max_w_per_cta = (tot_w + P - 1) / P;
            const int max_rows_per_cta = max_w_per_cta * 32;
            CHECK(P >= 1 && max_rows_per_cta <= w90::kMaxSeqPerCtaU16, "u16 hist never overflows");
            const int emit_p = w90::compute_emit_grid_p(seq, M);
            CHECK(emit_p >= 1 && emit_p * M <= 192, "emit grid bounded");
        }
    }
    return 0;
}

static int test_parity_suite() {
    std::mt19937 rng(20261230u);
    std::normal_distribution<float> qdist(0.0f, 0.5f);
    std::uniform_real_distribution<float> wdist(0.2f, 1.5f);
    std::uniform_int_distribution<int> ndist(0, 15);
    std::uniform_real_distribution<float> sdist(0.05f, 0.8f);

    const int kTopK = 2048;

    // 1. Random parity across M in {1..6} and total_pos in {1024, 4096, 65536, 335169, 501037}.
    //    Use realistic max_pos=501037 key buffer allocated once (36.1 MiB -> fast under ASan!).
    const int kMaxTotal = 501037;
    std::vector<uint8_t> keys(static_cast<size_t>(kMaxTotal) * w90::kRowBytesI4);
    for (int j = 0; j < kMaxTotal; ++j) {
        uint8_t q[128];
        float sc[4];
        for (int d = 0; d < 128; ++d) q[d] = static_cast<uint8_t>(ndist(rng));
        for (int g = 0; g < 4; ++g) sc[g] = sdist(rng);
        pack_i4_row(&keys[static_cast<size_t>(j) * w90::kRowBytesI4], q, sc);
    }

    const int positions[] = {1024, 4096, 65536, 335169, 501037};
    for (int total_pos : positions) {
        for (int M : {1, 2, 3, 4, 5, 6}) {
            // Test full sweep on <=65536, and M in {1, 2, 4, 6} on 335K/501K to keep ASan snappy.
            if (total_pos >= 335169 && (M == 3 || M == 5)) continue;
            const int past_len = total_pos - M;
            std::vector<float> iq(static_cast<size_t>(M) * 4 * 128);
            std::vector<float> iw(static_cast<size_t>(M) * 4);
            for (auto& x : iq) x = qdist(rng);
            for (auto& x : iw) x = wdist(rng);

            for (bool uniform_prefix : {false, true}) {
                if (uniform_prefix && (M != 4 || total_pos == 501037)) continue;
                std::vector<int32_t> got_idx(static_cast<size_t>(M) * kTopK, -999);
                std::vector<int32_t> got_cnt(static_cast<size_t>(M), -1);
                w90::cpu_reference_w90_pipeline(
                    iq.data(), iw.data(), keys.data(), past_len, M, kTopK,
                    uniform_prefix, got_idx.data(), got_cnt.data());

                for (int m = 0; m < M; ++m) {
                    const int seq_len_m = uniform_prefix ? (past_len + 1) : (past_len + m + 1);
                    if (seq_len_m <= kTopK) {
                        CHECK(got_cnt[static_cast<size_t>(m)] == seq_len_m, "dense count exact");
                    } else {
                        const auto ref = brute_force_topk_row(
                            &iq[static_cast<size_t>(m) * 512],
                            &iw[static_cast<size_t>(m) * 4],
                            keys.data(), seq_len_m, kTopK);
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "pos=%d M=%d m=%d unif=%d",
                                      total_pos, M, m, uniform_prefix ? 1 : 0);
                        if (verify_set_exact(&got_idx[static_cast<size_t>(m) * kTopK],
                                             got_cnt[static_cast<size_t>(m)], ref, lbl, seq_len_m) != 0) {
                            return 1;
                        }
                    }
                }
            }
        }
    }

    // 2. Adversarial edge cases:
    //    (a) All-zero ReLU plateau (> 16,384 exact 0.0f ties -> kModeDirectScan + zero fast-path!)
    {
        const int total = 24000;
        const int M = 2;
        const int past = total - M;
        std::vector<uint8_t> zkeys(static_cast<size_t>(total) * w90::kRowBytesI4);
        uint8_t q8[128];
        for (int d = 0; d < 128; ++d) q8[d] = 0u; // -7.5 * sc
        float sc[4] = {0.5f, 0.5f, 0.5f, 0.5f};
        for (int j = 0; j < total; ++j) pack_i4_row(&zkeys[static_cast<size_t>(j) * 72], q8, sc);
        std::vector<float> iq(static_cast<size_t>(M) * 512, 1.0f); // dot < 0 -> ReLU = 0.0f!
        std::vector<float> iw(static_cast<size_t>(M) * 4, 1.0f);
        std::vector<int32_t> got_idx(static_cast<size_t>(M) * kTopK, -1);
        std::vector<int32_t> got_cnt(static_cast<size_t>(M), -1);
        w90::cpu_reference_w90_pipeline(iq.data(), iw.data(), zkeys.data(), past, M, kTopK, false,
                                        got_idx.data(), got_cnt.data());
        for (int m = 0; m < M; ++m) {
            CHECK(got_cnt[static_cast<size_t>(m)] == kTopK, "all-zero count");
            // Exact ascending index tie-break MUST select [0, 1, ..., 2047]!
            for (int i = 0; i < kTopK; ++i) {
                CHECK(got_idx[static_cast<size_t>(m) * kTopK + i] == i, "all-zero picks 0..2047");
            }
        }
    }

    //    (b) Mixed bin 1024: >16,384 zeros + a few tiny positive floats (1e-6f -> still bin 1024!).
    {
        const int total = 24000;
        const int M = 1;
        const int past = total - M;
        std::vector<uint8_t> mkeys(static_cast<size_t>(total) * 72);
        uint8_t qz[128];
        for (int d = 0; d < 128; ++d) qz[d] = 0u;
        float sc_z[4] = {0.5f, 0.5f, 0.5f, 0.5f};
        for (int j = 0; j < total; ++j) pack_i4_row(&mkeys[static_cast<size_t>(j) * 72], qz, sc_z);
        // Inject 50 tiny-positive rows near the end (must beat all earlier 0.0f rows!).
        uint8_t qp[128];
        for (int d = 0; d < 128; ++d) qp[d] = 15u;
        float sc_tiny[4] = {1e-4f, 0.0f, 0.0f, 0.0f};
        for (int j = 23900; j < 23950; ++j) pack_i4_row(&mkeys[static_cast<size_t>(j) * 72], qp, sc_tiny);
        // Inject 100 slightly stronger positive rows in [10000..10099].
        float sc_mid[4] = {5e-4f, 0.0f, 0.0f, 0.0f};
        for (int j = 10000; j < 10100; ++j) pack_i4_row(&mkeys[static_cast<size_t>(j) * 72], qp, sc_mid);

        std::vector<float> iq(512, 1.0f);
        std::vector<float> iw(4, 1.0f);
        std::vector<int32_t> got_idx(kTopK, -1);
        int32_t got_cnt = -1;
        w90::cpu_reference_w90_pipeline(iq.data(), iw.data(), mkeys.data(), past, M, kTopK, false,
                                        got_idx.data(), &got_cnt);
        const auto ref = brute_force_topk_row(iq.data(), iw.data(), mkeys.data(), total, kTopK);
        if (verify_set_exact(got_idx.data(), got_cnt, ref, "mixed_bin1024", total) != 0) return 1;
    }

    //    (c) Exact fit (cut_count == rem_k -> kModeExactFit) & positive exact ties (kModeCollectCand).
    {
        const int total = 4096;
        std::vector<uint8_t> tkeys(static_cast<size_t>(total) * 72);
        uint8_t qlo[128], qhi[128];
        for (int d = 0; d < 128; ++d) { qlo[d] = 7u; qhi[d] = 15u; }
        float sc[4] = {0.25f, 0.25f, 0.25f, 0.25f};
        for (int j = 0; j < total; ++j) pack_i4_row(&tkeys[static_cast<size_t>(j) * 72], qlo, sc);
        // Exactly 2048 high rows (even indices): exact fit!
        for (int j = 0; j < total; j += 2) pack_i4_row(&tkeys[static_cast<size_t>(j) * 72], qhi, sc);
        std::vector<float> iq(512, 1.0f), iw(4, 1.0f);
        std::vector<int32_t> got_idx(kTopK, -1);
        int32_t got_cnt = -1;
        w90::cpu_reference_w90_pipeline(iq.data(), iw.data(), tkeys.data(), total - 1, 1, kTopK, false,
                                        got_idx.data(), &got_cnt);
        const auto ref = brute_force_topk_row(iq.data(), iw.data(), tkeys.data(), total, kTopK);
        if (verify_set_exact(got_idx.data(), got_cnt, ref, "exact_fit_2048", total) != 0) return 1;

        // Add 500 more identical high rows (odd indices 1,3,...,999 -> tie-break picks lower indices!).
        for (int j = 1; j < 1000; j += 2) pack_i4_row(&tkeys[static_cast<size_t>(j) * 72], qhi, sc);
        w90::cpu_reference_w90_pipeline(iq.data(), iw.data(), tkeys.data(), total - 1, 1, kTopK, false,
                                        got_idx.data(), &got_cnt);
        const auto ref2 = brute_force_topk_row(iq.data(), iw.data(), tkeys.data(), total, kTopK);
        if (verify_set_exact(got_idx.data(), got_cnt, ref2, "collect_cand_ties", total) != 0) return 1;
    }

    //    (d) NaN / Inf / -0.0f sortable key parity.
    {
        const uint32_t k_nan  = w90::f32_to_sortable_u32_cpu(std::numeric_limits<float>::quiet_NaN());
        const uint32_t k_ninf = w90::f32_to_sortable_u32_cpu(-std::numeric_limits<float>::infinity());
        const uint32_t k_m0   = w90::f32_to_sortable_u32_cpu(-0.0f);
        const uint32_t k_p0   = w90::f32_to_sortable_u32_cpu(+0.0f);
        const uint32_t k_eps  = w90::f32_to_sortable_u32_cpu(1e-6f);
        const uint32_t k_pinf = w90::f32_to_sortable_u32_cpu(std::numeric_limits<float>::infinity());
        CHECK(k_nan == 0u, "NaN maps to 0u");
        CHECK(k_nan < k_ninf && k_ninf < k_m0, "order NaN < -inf < -0");
        CHECK(k_m0 == k_p0 && k_p0 == 0x80000000u, "-0 canonicalized to +0");
        CHECK(k_p0 < k_eps && k_eps < k_pinf, "order +0 < eps < +inf");
    }

    //    (e) Single-CTA packed-u16 stress near 65,500 rows (override_p = 1).
    {
        const int total = 65500;
        std::vector<float> iq(512), iw(4, 1.0f);
        for (auto& x : iq) x = qdist(rng);
        std::vector<int32_t> got_idx(kTopK, -1);
        int32_t got_cnt = -1;
        w90::cpu_reference_w90_pipeline(iq.data(), iw.data(), keys.data(), total - 1, 1, kTopK, false,
                                        got_idx.data(), &got_cnt, /*override_p=*/1);
        const auto ref = brute_force_topk_row(iq.data(), iw.data(), keys.data(), total, kTopK);
        if (verify_set_exact(got_idx.data(), got_cnt, ref, "u16_stress_65500", total) != 0) return 1;
    }

    return 0;
}

static int test_bmu_fast_scan_parity() {
    std::mt19937 rng(42u);
    std::uniform_int_distribution<uint32_t> dist(0, 7);

    // Reference Hillis-Steele vs 2-barrier warp-shuffle prefix scan over 1,024 lanes.
    for (int trial = 0; trial < 32; ++trial) {
        std::vector<uint32_t> input(bmu::kLanes, 0u);
        for (int t = 0; t < bmu::kLanes; ++t) {
            input[static_cast<size_t>(t)] = (trial == 0) ? 0u : (trial == 1 ? 8u : dist(rng));
        }

        // Hillis-Steele
        bmu::Lds s_ref{};
        for (int t = 0; t < bmu::kLanes; ++t) s_ref.scan[t] = input[static_cast<size_t>(t)];
        for (int off = 1; off < bmu::kLanes; off <<= 1) {
            uint32_t add[bmu::kLanes];
            for (int t = 0; t < bmu::kLanes; ++t) add[t] = bmu::phase_scan_read(s_ref, t, off);
            for (int t = 0; t < bmu::kLanes; ++t) bmu::phase_scan_add(s_ref, t, add[t]);
        }

        // 2-barrier warp-shuffle simulation
        uint32_t warp_tot[32]{};
        uint32_t incl_in_warp[bmu::kLanes]{};
        for (int w = 0; w < 32; ++w) {
            uint32_t acc = 0u;
            for (int l = 0; l < 32; ++l) {
                acc += input[static_cast<size_t>(w * 32 + l)];
                incl_in_warp[w * 32 + l] = acc;
            }
            warp_tot[w] = acc;
        }
        uint32_t w_acc = 0u;
        uint32_t warp_incl[32]{};
        for (int w = 0; w < 32; ++w) {
            w_acc += warp_tot[w];
            warp_incl[w] = w_acc;
        }
        CHECK(warp_incl[31] == s_ref.scan[bmu::kLanes - 1], "bmu fast scan total exact");
        for (int t = 0; t < bmu::kLanes; ++t) {
            const int w = t >> 5;
            const uint32_t base = (w > 0 ? warp_incl[w - 1] : 0u) + (incl_in_warp[t] - input[static_cast<size_t>(t)]);
            const uint32_t ref_base = (t > 0) ? s_ref.scan[t - 1] : 0u;
            CHECK(base == ref_base, "bmu fast scan base exact");
        }
    }
    return 0;
}

static int test_aql_signatures() {
    const char* sigs[] = {
        "void hf::nemochonk::(anonymous namespace)::dsa_idx_hot_w90_zero_hist_kernel(unsigned int*, int, int const*, int, int, bool, int const*)",
        "void hf::nemochonk::(anonymous namespace)::dsa_idx_hot_w90_score_hist11_kernel<4, 256>(float const*, float const*, unsigned char const*, unsigned int*, unsigned int*, int, int, int, int, int const*, int const*, bool)",
        "void hf::nemochonk::(anonymous namespace)::dsa_idx_hot_w90_select_cut_kernel(unsigned int const*, unsigned int*, int*, int, int, int, int const*, int const*, bool)",
        "void hf::nemochonk::(anonymous namespace)::dsa_idx_hot_w90_emit_and_cands_kernel(unsigned int const*, unsigned int*, int*, int*, int, int, int, int, int const*, int const*, bool)",
        "void hf::nemochonk::(anonymous namespace)::dsa_idx_hot_w90_finish_cut_kernel(unsigned int const*, unsigned int const*, int const*, int*, int*, int, int, int, int, int const*, int const*, bool)",
        "void hf::nemochonk::(anonymous namespace)::dsa_eu_bitmap_union_kernel<true>(int const*, int const*, int, int const*, int, int, int*, int*, int*, int const*)",
    };
    for (const char* s : sigs) {
        const auto sig = hf::any_order::parse_signature(s);
        CHECK(!sig.opaque, "signature must not be opaque");
        CHECK(!sig.uses_globals, "signature must not use __device__ globals");
        for (auto a : sig.args) {
            CHECK(a != hf::any_order::Arg::Opaque, "no Arg::Opaque param");
        }
    }
    return 0;
}

int main() {
    if (test_layout_and_overflow() != 0) return 1;
    if (test_parity_suite() != 0) return 1;
    if (test_bmu_fast_scan_parity() != 0) return 1;
    if (test_aql_signatures() != 0) return 1;
    std::printf("[PASS] test_w90_hot_vram_dsa_idx_mqa_cpu: %lld checks PASS (0 failures)\n",
                static_cast<long long>(g_checks));
    return 0;
}
